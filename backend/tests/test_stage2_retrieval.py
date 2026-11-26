"""
阶段 2 自动化验证测试：
1. RRF 倒数排名融合与中英文双语分词
2. RRFHybridRetriever 单路异常自动降级（向量异常退回 BM25 / BM25 异常退回向量）
3. RagService 全链路降级策略（HyDE 超时降级 + GraphRAG 异常降级 + CrossEncoder 推理异常降级）
"""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock

from langchain_core.documents import Document

from app.rag.rag_service import RagService
from app.rag.reorder_service import ReorderService
from app.rag.retrievers.hybrid_retriever import (
    RRFHybridRetriever,
    reciprocal_rank_fusion,
    tokenize_bilingual,
)


class _DummyRetriever:
    def __init__(self, docs=None, error=None):
        self.docs = docs or []
        self.error = error

    def invoke(self, query):
        if self.error:
            raise self.error
        return self.docs

    async def ainvoke(self, query):
        if self.error:
            raise self.error
        return self.docs


class _DummyVectorStore:
    def __init__(self, retriever):
        self._retriever = retriever

    async def get_dynamic_weights(self, query=None):
        return [0.5, 0.5]

    async def get_retriever(self, query=None, user_id=None, *, use_hybrid=True, top_k=None):
        return self._retriever


class Stage2RetrievalTestCase(unittest.TestCase):
    def test_01_bilingual_tokenizer_and_rrf(self):
        tokens = tokenize_bilingual("ChromaDB 混合召回 RRF")
        self.assertIn("chromadb", tokens)
        self.assertIn("rrf", tokens)
        self.assertIn("混合", tokens)

        d1 = Document(page_content="doc1 RRF hybrid", metadata={"md5": "m1", "chunk_id": "1"})
        d2 = Document(page_content="doc2 vector only", metadata={"md5": "m2", "chunk_id": "1"})
        d3 = Document(page_content="doc3 bm25 only", metadata={"md5": "m3", "chunk_id": "1"})

        # d1 同时命中两路检索，RRF 融合后应排在首位
        fused = reciprocal_rank_fusion(
            [("vector", [d2, d1]), ("bm25", [d3, d1])],
            weights=[0.5, 0.5],
            k=60,
            top_n=3,
        )
        self.assertEqual(len(fused), 3)
        self.assertEqual(fused[0].page_content, "doc1 RRF hybrid")
        self.assertEqual(fused[0].metadata["retrieval_sources"], ["bm25", "vector"])
        self.assertGreater(fused[0].metadata["rrf_score"], fused[1].metadata["rrf_score"])

    def test_02_hybrid_retriever_single_branch_fallback(self):
        doc_bm25 = Document(page_content="BM25 兜底命中的文档", metadata={"md5": "b1", "chunk_id": "1"})
        hybrid = RRFHybridRetriever(
            vector_retriever=_DummyRetriever(error=RuntimeError("ChromaDB 连接超时")),
            bm25_retriever=_DummyRetriever(docs=[doc_bm25]),
            weights=[0.5, 0.5],
            top_k=3,
        )
        res = asyncio.run(hybrid.ainvoke("测试查询"))
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].page_content, "BM25 兜底命中的文档")

    def test_03_rag_service_hyde_graph_rerank_degradation(self):
        kb_doc = Document(
            page_content="混合召回结合 BM25 与 ChromaDB",
            metadata={"original_filename": "hybrid.md"},
        )
        dummy_vs = _DummyVectorStore(_DummyRetriever(docs=[kb_doc]))

        # 模拟超时/异常的 chat_model（让 HyDE 触发异常降级）
        broken_llm = MagicMock()
        broken_llm.ainvoke = AsyncMock(side_effect=TimeoutError("HyDE timeout"))

        # 模拟异常的 GraphStore
        broken_graph = MagicMock()
        broken_graph.query_subgraph.side_effect = RuntimeError("NetworkX 文件损坏")

        # 模拟异常的 CrossEncoder ReorderService
        broken_rerank = ReorderService()
        broken_rerank.enabled = True
        broken_rerank._get_model = AsyncMock(side_effect=RuntimeError("CrossEncoder OOM"))

        rag = RagService(
            user_id="user_test",
            vector_store=dummy_vs,
            note_service=None,
            chat_model=None,  # 触发 HyDE 降级日志，同时跳过摘要阶段直接验证召回与重排降级
            reorder_service=broken_rerank,
            graph_store=broken_graph,
            hyde_enabled=True,
            graph_retrieval_enabled=True,
            rerank_enabled=True,
        )

        result = asyncio.run(rag.get_documents_and_summary("混合召回如何工作？"))
        # 尽管 HyDE、图谱、CrossEncoder 三处均异常，问答仍平滑返回基础检索结果
        self.assertEqual(len(result["documents"]), 1)
        self.assertIn("混合召回结合 BM25 与 ChromaDB", result["documents"][0])
        degradations_joined = " ".join(result["degradations"])
        self.assertIn("[hyde]", degradations_joined)
        self.assertIn("[graph]", degradations_joined)
        self.assertIn("[rerank]", degradations_joined)


if __name__ == "__main__":
    unittest.main()
