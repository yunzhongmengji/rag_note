"""
Celery 文档异步解析、向量入库与轻量 GraphRAG 构建任务。
核心保障：
1. 严格按 user_id 隔离（MySQL / ChromaDB metadata / NetworkX 用户图谱）
2. 全链路进度更新（pending -> parsing -> indexing -> graph_building -> completed）
3. 失败自动回滚（清理 ChromaDB 已写向量 + 回滚 NetworkX 节点边 + 清理提取图片 + 标记 MySQL 状态），保障多库一致
"""

import os
from datetime import datetime
from typing import Any

from app.core.logger_handler import logger
from app.db.db_config import SyncSessionLocal, init_db_sync
from app.models.document_task import DocumentMD5Record, DocumentTask
from app.rag.graph.entity_extractor import EntityExtractor
from app.rag.graph.graph_store import UserGraphStore, user_graph_store
from app.tasks.celery_app import celery_app
from app.utils.image_extractor import delete_image_directory


def _update_task_state(
    session_factory,
    task_id: str,
    *,
    status: str,
    progress: int | None = None,
    chunk_count: int | None = None,
    graph_nodes: int | None = None,
    graph_edges: int | None = None,
    error_message: str | None = None,
) -> None:
    with session_factory() as db:
        task = db.query(DocumentTask).filter(DocumentTask.task_id == task_id).first()
        if not task:
            return
        task.status = status
        if progress is not None:
            task.progress = progress
        if chunk_count is not None:
            task.chunk_count = chunk_count
        if graph_nodes is not None:
            task.graph_nodes = graph_nodes
        if graph_edges is not None:
            task.graph_edges = graph_edges
        if error_message is not None:
            task.error_message = error_message
        db.commit()


def _update_md5_state(
    session_factory,
    user_id: str,
    md5: str,
    *,
    status: str,
    chunk_count: int | None = None,
    graph_nodes: int | None = None,
    graph_edges: int | None = None,
) -> None:
    with session_factory() as db:
        record = (
            db.query(DocumentMD5Record)
            .filter(DocumentMD5Record.user_id == user_id, DocumentMD5Record.md5 == md5)
            .first()
        )
        if not record:
            return
        record.status = status
        if chunk_count is not None:
            record.chunk_count = chunk_count
        if graph_nodes is not None:
            record.graph_nodes = graph_nodes
        if graph_edges is not None:
            record.graph_edges = graph_edges
        db.commit()


def process_document_ingestion_pipeline(
    task_id: str,
    user_id: str,
    md5: str,
    filename: str,
    file_path: str,
    *,
    vector_store=None,
    graph_store: UserGraphStore | None = None,
    entity_extractor: EntityExtractor | None = None,
    session_factory=None,
    cleanup_file: bool = True,
) -> dict[str, Any]:
    """
    同步执行文档解析 -> 切分 -> ChromaDB 写入 -> NetworkX 图谱构建 -> MySQL 状态落库。
    发生任何异常时执行回滚，确保 MySQL / ChromaDB / NetworkX 三方数据一致。
    """
    if session_factory is None:
        init_db_sync()
        session_factory = SyncSessionLocal

    if vector_store is None:
        from app.rag.vector_store import VectorStoreService

        vector_store = VectorStoreService()

    active_graph_store = graph_store or user_graph_store
    active_extractor = entity_extractor or EntityExtractor()

    vectors_written = False
    graph_written = False

    try:
        # 1. 进入解析阶段
        _update_task_state(session_factory, task_id, status="parsing", progress=10)
        _update_md5_state(session_factory, user_id, md5, status="processing")

        if not file_path or not os.path.exists(file_path):
            raise FileNotFoundError(f"暂存文件不存在: {file_path}")

        documents = vector_store.get_file_document_sync(file_path, md5=md5, user_id=user_id)
        if not documents:
            raise ValueError(f"文档 {filename} 解析结果为空")

        split_docs = vector_store.split_documents_sync(documents)
        if not split_docs:
            raise ValueError(f"文档 {filename} 切分结果为空")

        now_iso = datetime.now().isoformat()
        for doc in split_docs:
            doc.metadata["user_id"] = user_id
            doc.metadata["md5"] = md5
            doc.metadata["original_filename"] = filename
            doc.metadata["filename"] = filename
            doc.metadata["created_at"] = now_iso

        chunk_count = len(split_docs)
        _update_task_state(
            session_factory, task_id, status="indexing", progress=45, chunk_count=chunk_count
        )

        # 2. 向量化写入 ChromaDB
        vector_store.vectors_store.add_documents(split_docs)
        vectors_written = True

        # 3. 轻量 GraphRAG（NetworkX 用户级实体关系图谱构建）
        _update_task_state(session_factory, task_id, status="graph_building", progress=75)
        entities, relations = active_extractor.extract_from_documents_sync(split_docs)
        graph_nodes, graph_edges = active_graph_store.add_document_graph(
            user_id=user_id,
            md5=md5,
            filename=filename,
            entities=entities,
            relations=relations,
        )
        graph_written = True

        # 4. 兼容旧版 MD5 文件记录（供历史接口平滑过渡）
        try:
            vector_store.save_md5_hex_sync(md5, filename, filename, user_id)
        except Exception as e:
            logger.warning(f"【Celery入库】同步旧版 MD5 文件失败（已忽略，以 MySQL 为准）: {e}")

        # 5. 更新 MySQL 元数据与任务完成状态
        _update_md5_state(
            session_factory,
            user_id,
            md5,
            status="completed",
            chunk_count=chunk_count,
            graph_nodes=graph_nodes,
            graph_edges=graph_edges,
        )
        _update_task_state(
            session_factory,
            task_id,
            status="completed",
            progress=100,
            chunk_count=chunk_count,
            graph_nodes=graph_nodes,
            graph_edges=graph_edges,
        )

        logger.info(
            f"【Celery入库】任务 {task_id} 完成: user={user_id}, file={filename}, "
            f"chunks={chunk_count}, graph=({graph_nodes}N/{graph_edges}E)"
        )
        return {
            "task_id": task_id,
            "status": "completed",
            "md5": md5,
            "filename": filename,
            "chunk_count": chunk_count,
            "graph_nodes": graph_nodes,
            "graph_edges": graph_edges,
        }

    except Exception as exc:
        logger.error(
            f"【Celery入库】任务 {task_id} 失败，开始执行双库回滚: {exc}", exc_info=True
        )
        rollback_errors: list[str] = []

        if vectors_written:
            try:
                vector_store.vectors_store.delete(
                    where={"$and": [{"user_id": user_id}, {"md5": md5}]}
                )
                logger.info(f"【Celery回滚】已清理 ChromaDB 向量: user={user_id}, md5={md5}")
            except Exception as rb_err:
                rollback_errors.append(f"ChromaDB回滚失败: {rb_err}")
                logger.error(f"【Celery回滚】清理 ChromaDB 失败: {rb_err}")

        if graph_written:
            try:
                active_graph_store.remove_document(user_id, md5)
                logger.info(f"【Celery回滚】已回滚 NetworkX 图谱: user={user_id}, md5={md5}")
            except Exception as rb_err:
                rollback_errors.append(f"GraphRAG回滚失败: {rb_err}")
                logger.error(f"【Celery回滚】回滚 NetworkX 图谱失败: {rb_err}")

        try:
            delete_image_directory(user_id, md5)
        except Exception as img_err:
            logger.warning(f"【Celery回滚】清理 PDF 提取图片失败: {img_err}")

        final_status = "rolled_back" if (vectors_written or graph_written) and not rollback_errors else "failed"
        error_detail = str(exc)
        if rollback_errors:
            error_detail += " | " + "; ".join(rollback_errors)

        _update_md5_state(
            session_factory,
            user_id,
            md5,
            status="failed",
            chunk_count=0,
            graph_nodes=0,
            graph_edges=0,
        )
        _update_task_state(
            session_factory,
            task_id,
            status=final_status,
            error_message=error_detail,
        )
        raise

    finally:
        if cleanup_file and file_path and os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError as e:
                logger.warning(f"【Celery入库】清理暂存文件失败 {file_path}: {e}")


if celery_app is not None:

    @celery_app.task(
        bind=True,
        name="app.tasks.document_tasks.ingest_document_task",
        max_retries=2,
        default_retry_delay=10,
    )
    def ingest_document_task(
        self, task_id: str, user_id: str, md5: str, filename: str, file_path: str
    ) -> dict[str, Any]:
        """Celery 异步入库入口任务"""
        return process_document_ingestion_pipeline(
            task_id=task_id,
            user_id=user_id,
            md5=md5,
            filename=filename,
            file_path=file_path,
        )
else:

    def ingest_document_task(
        task_id: str, user_id: str, md5: str, filename: str, file_path: str
    ) -> dict[str, Any]:
        """未安装 celery 时的同步回退入口"""
        return process_document_ingestion_pipeline(
            task_id=task_id,
            user_id=user_id,
            md5=md5,
            filename=filename,
            file_path=file_path,
        )
