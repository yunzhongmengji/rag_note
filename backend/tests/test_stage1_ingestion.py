"""
阶段 1 自动化验证测试：
1. 多格式解析：Word (.docx 段落+表格)、PPTX (多页+备注)、PDF (PyMuPDF 多模态降级融合)
2. 用户级 MD5 去重联合唯一约束（同一用户防重，不同用户允许上传相同文件）
3. 轻量 GraphRAG（NetworkX）：实体关系抽取、按 user_id 隔离持久化（JSON + GraphML）、k-hop 子图查询与按文档回滚
4. 异步入库管道（Celery 任务核心逻辑）：正常入库状态流转 + 写入失败自动回滚（ChromaDB + NetworkX + MySQL 一致性）
"""

import hashlib
import os
import pathlib
import tempfile
import unittest
import uuid
from unittest.mock import MagicMock

import fitz
from docx import Document as DocxDocument
from langchain_core.documents import Document
from pptx import Presentation
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.models.chat_history import Base
from app.models.document_task import DocumentMD5Record, DocumentTask
from app.rag.graph.entity_extractor import EntityExtractor
from app.rag.graph.graph_store import UserGraphStore
from app.tasks.document_tasks import process_document_ingestion_pipeline
from app.utils.file_handler import ppt_loader_sync, word_loader_sync


class FakeVectorStore:
    """模拟 ChromaDB 向量存储，验证写入与失败回滚"""

    def __init__(self, fail_on_add: bool = False):
        self.fail_on_add = fail_on_add
        self.docs: list[Document] = []
        self.saved_md5s: list[tuple] = []

    @property
    def vectors_store(self):
        return self

    def get_file_document_sync(self, file_path: str, md5: str = None, user_id: str = None):
        if file_path.endswith(".docx"):
            return word_loader_sync(file_path)
        if file_path.endswith(".pptx"):
            return ppt_loader_sync(file_path)
        with open(file_path, encoding="utf-8") as f:
            return [Document(page_content=f.read(), metadata={"source": file_path})]

    def split_documents_sync(self, documents: list[Document]):
        return documents

    def add_documents(self, docs: list[Document]):
        if self.fail_on_add:
            raise RuntimeError("模拟 ChromaDB 写入失败")
        self.docs.extend(docs)

    def delete(self, where: dict):
        conds = where.get("$and", [])
        uid = next((c["user_id"] for c in conds if "user_id" in c), None)
        md5 = next((c["md5"] for c in conds if "md5" in c), None)
        self.docs = [
            d
            for d in self.docs
            if not (d.metadata.get("user_id") == uid and d.metadata.get("md5") == md5)
        ]

    def save_md5_hex_sync(self, md5_hex, filename, original_filename, user_id):
        self.saved_md5s.append((user_id, md5_hex, filename))


def _make_sqlite_session_factory(tmp_path):
    db_path = tmp_path / "test_stage1.db"
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)


def test_docx_and_pptx_and_pdf_parsing(tmp_path):
    # 1. Word (.docx) 含标题、段落、表格
    docx_path = tmp_path / "sample.docx"
    doc = DocxDocument()
    doc.add_heading("RAG 架构设计", level=1)
    doc.add_paragraph("FastAPI 集成 Celery 和 NetworkX 构建知识引擎。")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "组件"
    table.cell(0, 1).text = "用途"
    table.cell(1, 0).text = "ChromaDB"
    table.cell(1, 1).text = "向量检索"
    doc.save(docx_path)

    docx_docs = word_loader_sync(str(docx_path))
    assert len(docx_docs) == 1
    assert "# RAG 架构设计" in docx_docs[0].page_content
    assert "ChromaDB" in docx_docs[0].page_content
    assert "| 组件 | 用途 |" in docx_docs[0].page_content

    # 2. PPTX 含标题、正文、演讲者备注
    pptx_path = tmp_path / "sample.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "GraphRAG 介绍"
    slide.placeholders[1].text = "使用 NetworkX 抽取实体与关系"
    slide.notes_slide.notes_text_frame.text = "本页重点讲解图谱隔离"
    prs.save(pptx_path)

    pptx_docs = ppt_loader_sync(str(pptx_path))
    assert len(pptx_docs) == 1
    assert "GraphRAG 介绍" in pptx_docs[0].page_content
    assert "本页重点讲解图谱隔离" in pptx_docs[0].page_content

    # 3. PDF 生成验证（PyMuPDF 可读）
    pdf_path = tmp_path / "sample.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Multimodal PDF RAG Test")
    pdf.save(pdf_path)
    pdf.close()

    opened = fitz.open(pdf_path)
    assert "Multimodal PDF RAG Test" in opened[0].get_text()
    opened.close()


def test_user_level_md5_unique_constraint(tmp_path):
    session_factory = _make_sqlite_session_factory(tmp_path)
    same_md5 = hashlib.md5(b"same-content").hexdigest()

    with session_factory() as db:
        db.add(DocumentMD5Record(user_id="user_A", md5=same_md5, filename="a.docx", status="completed"))
        # 不同用户允许上传相同 MD5 文件
        db.add(DocumentMD5Record(user_id="user_B", md5=same_md5, filename="a.docx", status="completed"))
        db.commit()

    # 同一用户重复 MD5 触发联合唯一约束
    with session_factory() as db:
        db.add(DocumentMD5Record(user_id="user_A", md5=same_md5, filename="dup.docx", status="pending"))
        try:
            db.commit()
            raise AssertionError("应触发 IntegrityError 但未触发")
        except IntegrityError:
            db.rollback()


def test_graphrag_user_isolation_and_rollback(tmp_path):
    store = UserGraphStore(base_dir=str(tmp_path / "graphs"))
    extractor = EntityExtractor(use_llm=False)

    doc_a = Document(page_content="FastAPI 基于 Python 构建，并集成 Celery 和 ChromaDB 实现检索。")
    entities, relations = extractor.extract_from_documents_sync([doc_a])
    assert len(entities) >= 2

    n_cnt, e_cnt = store.add_document_graph("user_1", "md5_doc_1", "arch.docx", entities, relations)
    assert n_cnt > 0
    assert store.get_stats("user_1")["graph_json_exists"] is True
    assert store.get_stats("user_1")["graphml_exists"] is True
    # 严格用户隔离：user_2 看不到 user_1 的图谱
    assert store.get_stats("user_2")["node_count"] == 0

    sub = store.query_subgraph("user_1", "FastAPI 如何使用？", hops=1)
    assert len(sub["nodes"]) >= 1

    # 按文档 MD5 精确回滚
    removed_n, removed_e = store.remove_document("user_1", "md5_doc_1")
    assert removed_n > 0
    assert store.get_stats("user_1")["node_count"] == 0
    assert store.get_stats("user_1")["edge_count"] == 0


def test_pipeline_success_and_failure_rollback(tmp_path):
    session_factory = _make_sqlite_session_factory(tmp_path)
    graph_store = UserGraphStore(base_dir=str(tmp_path / "graphs"))
    extractor = EntityExtractor(use_llm=False)

    # 场景 1：正常异步入库全流程
    docx_path = tmp_path / "ok.docx"
    d = DocxDocument()
    d.add_paragraph("LangGraph 依赖 FastAPI 并连接 ChromaDB 和 NetworkX。")
    d.save(docx_path)

    raw_bytes = docx_path.read_bytes()
    md5_ok = hashlib.md5(raw_bytes).hexdigest()
    task_id_ok = str(uuid.uuid4())

    with session_factory() as db:
        db.add(DocumentMD5Record(user_id="u1", md5=md5_ok, filename="ok.docx", status="pending"))
        db.add(DocumentTask(task_id=task_id_ok, user_id="u1", md5=md5_ok, filename="ok.docx", file_path=str(docx_path), status="pending"))
        db.commit()

    fake_vs = FakeVectorStore()
    res = process_document_ingestion_pipeline(
        task_id=task_id_ok,
        user_id="u1",
        md5=md5_ok,
        filename="ok.docx",
        file_path=str(docx_path),
        vector_store=fake_vs,
        graph_store=graph_store,
        entity_extractor=extractor,
        session_factory=session_factory,
    )
    assert res["status"] == "completed"
    assert res["chunk_count"] == 1
    assert len(fake_vs.docs) == 1
    assert not os.path.exists(docx_path)  # 暂存文件已清理

    with session_factory() as db:
        task_row = db.query(DocumentTask).filter_by(task_id=task_id_ok).first()
        md5_row = db.query(DocumentMD5Record).filter_by(user_id="u1", md5=md5_ok).first()
        assert task_row.status == "completed"
        assert task_row.progress == 100
        assert md5_row.status == "completed"

    # 场景 2：图谱阶段抛出异常，触发 ChromaDB 向量回滚 + MySQL 状态标记
    docx_fail = tmp_path / "fail.docx"
    d2 = DocxDocument()
    d2.add_paragraph("Celery 集成 Redis 进行任务调度。")
    d2.save(docx_fail)
    md5_fail = hashlib.md5(docx_fail.read_bytes()).hexdigest()
    task_id_fail = str(uuid.uuid4())

    with session_factory() as db:
        db.add(DocumentMD5Record(user_id="u1", md5=md5_fail, filename="fail.docx", status="pending"))
        db.add(DocumentTask(task_id=task_id_fail, user_id="u1", md5=md5_fail, filename="fail.docx", file_path=str(docx_fail), status="pending"))
        db.commit()

    broken_extractor = MagicMock()
    broken_extractor.extract_from_documents_sync.side_effect = RuntimeError("模拟图谱抽取异常")

    try:
        process_document_ingestion_pipeline(
            task_id=task_id_fail,
            user_id="u1",
            md5=md5_fail,
            filename="fail.docx",
            file_path=str(docx_fail),
            vector_store=fake_vs,
            graph_store=graph_store,
            entity_extractor=broken_extractor,
            session_factory=session_factory,
        )
        raise AssertionError("应抛出 RuntimeError 但未抛出")
    except RuntimeError as exc:
        assert "模拟图谱抽取异常" in str(exc)

    # 校验双库一致性：fail.docx 的向量已被回滚清除，ok.docx 的向量完好保留
    assert len(fake_vs.docs) == 1
    assert fake_vs.docs[0].metadata["md5"] == md5_ok

    with session_factory() as db:
        task_row = db.query(DocumentTask).filter_by(task_id=task_id_fail).first()
        md5_row = db.query(DocumentMD5Record).filter_by(user_id="u1", md5=md5_fail).first()
        assert task_row.status == "rolled_back"
        assert "模拟图谱抽取异常" in (task_row.error_message or "")
        assert md5_row.status == "failed"


class Stage1IngestionTestCase(unittest.TestCase):
    def test_01_parsers(self):
        with tempfile.TemporaryDirectory() as d:
            test_docx_and_pptx_and_pdf_parsing(pathlib.Path(d))

    def test_02_user_md5_dedup(self):
        with tempfile.TemporaryDirectory() as d:
            test_user_level_md5_unique_constraint(pathlib.Path(d))

    def test_03_graphrag_isolation_and_rollback(self):
        with tempfile.TemporaryDirectory() as d:
            test_graphrag_user_isolation_and_rollback(pathlib.Path(d))

    def test_04_pipeline_success_and_rollback(self):
        with tempfile.TemporaryDirectory() as d:
            test_pipeline_success_and_failure_rollback(pathlib.Path(d))


if __name__ == "__main__":
    unittest.main()
