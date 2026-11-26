"""
知识库管理服务层（已彻底移除旧版内存 TaskQueue / sse_models，
所有文档上传路由统一收口至阶段 1 的 Celery 异步解析、MD5 去重与 GraphRAG 链路）。
"""

import asyncio
import base64
import hashlib
import json
import os
import uuid
from collections.abc import AsyncGenerator

import magic
from fastapi import HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logger_handler import logger
from app.models.document_task import DocumentMD5Record, DocumentTask
from app.rag.graph.graph_store import user_graph_store
from app.rag.vector_store import VectorStoreService
from app.utils.path_tool import get_data_path

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".pptx", ".docx"}
ALLOWED_MIME_TYPES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
    "application/vnd.ms-powerpoint",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
MAX_FILE_SIZE = 20 * 1024 * 1024
MAX_FOLDER_SIZE = 200 * 1024 * 1024

IMAGE_MIME_MAP = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


class KnowledgeService:
    """知识库管理服务"""

    def __init__(self, vector_store: VectorStoreService | None = None):
        self._vector_store = vector_store

    @property
    def store(self) -> VectorStoreService:
        if self._vector_store is None:
            self._vector_store = VectorStoreService()
        return self._vector_store

    @staticmethod
    def _task_to_dict(task: DocumentTask) -> dict:
        return {
            "task_id": task.task_id,
            "user_id": task.user_id,
            "md5": task.md5,
            "filename": task.filename,
            "status": task.status,
            "progress": task.progress,
            "chunk_count": task.chunk_count,
            "graph_nodes": task.graph_nodes,
            "graph_edges": task.graph_edges,
            "error_message": task.error_message,
            "created_at": task.created_at.isoformat() if task.created_at else None,
            "updated_at": task.updated_at.isoformat() if task.updated_at else None,
        }

    async def handle_add_vector_async(
        self, file: UploadFile, user_id: str, db: AsyncSession
    ) -> dict:
        """
        统一异步文档入库核心入口：
        1. 校验文件大小与类型（PDF / DOCX / PPTX / MD / TXT）
        2. 计算内容 MD5，基于 MySQL (user_id, md5) 联合唯一约束防重
        3. 暂存文件并写入 DocumentTask(pending)，投递 Celery 异步队列
        """
        content = await file.read()
        await file.seek(0)

        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(status_code=400, detail="文件大小不能超过20MB")
        if not content:
            raise HTTPException(status_code=400, detail="上传文件内容不能为空")

        mime = magic.Magic(mime=True)
        file_type = mime.from_buffer(content)
        file_extension = os.path.splitext(file.filename or "")[1].lower()

        if file_type not in ALLOWED_MIME_TYPES and file_extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"文件类型不支持，目前支持 PDF、DOCX、PPTX、MD、TXT。"
                    f"检测到 MIME: {file_type}，扩展名: {file_extension}"
                ),
            )

        md5_hex = hashlib.md5(content).hexdigest()
        filename = file.filename or f"{md5_hex}{file_extension}"

        stmt = select(DocumentMD5Record).where(
            DocumentMD5Record.user_id == user_id,
            DocumentMD5Record.md5 == md5_hex,
        )
        existing = (await db.execute(stmt)).scalar_one_or_none()

        if existing and existing.status in ("pending", "processing", "completed"):
            raise HTTPException(
                status_code=409,
                detail=f"文件 {filename} 已存在或正在处理中（MD5: {md5_hex}，状态: {existing.status}）",
            )

        task_id = str(uuid.uuid4())
        upload_dir = os.path.join(get_data_path(), "uploads", user_id)
        os.makedirs(upload_dir, exist_ok=True)
        staged_path = os.path.join(upload_dir, f"{task_id}{file_extension}")
        with open(staged_path, "wb") as f:
            f.write(content)

        if existing and existing.status == "failed":
            existing.filename = filename
            existing.original_filename = filename
            existing.file_size = len(content)
            existing.status = "pending"
            existing.chunk_count = 0
            existing.graph_nodes = 0
            existing.graph_edges = 0
        else:
            db.add(
                DocumentMD5Record(
                    user_id=user_id,
                    md5=md5_hex,
                    filename=filename,
                    original_filename=filename,
                    file_size=len(content),
                    status="pending",
                )
            )

        task = DocumentTask(
            task_id=task_id,
            user_id=user_id,
            md5=md5_hex,
            filename=filename,
            file_path=staged_path,
            status="pending",
            progress=0,
        )
        db.add(task)

        try:
            await db.commit()
        except IntegrityError:
            await db.rollback()
            if os.path.exists(staged_path):
                os.remove(staged_path)
            raise HTTPException(
                status_code=409,
                detail=f"文件 {filename} 并发重复上传（MD5: {md5_hex}）",
            )

        try:
            from app.tasks.celery_app import celery_app
            from app.tasks.document_tasks import ingest_document_task

            if celery_app is None:
                raise RuntimeError("Celery 未安装，无法投递异步任务，请先安装 celery 依赖")

            ingest_document_task.apply_async(
                args=[task_id, user_id, md5_hex, filename, staged_path],
                task_id=task_id,
            )
        except Exception as e:
            logger.error(f"【异步入库】投递 Celery 任务失败 task_id={task_id}: {e}")
            if os.path.exists(staged_path):
                os.remove(staged_path)
            task.status = "failed"
            task.error_message = f"任务入队失败: {e}"
            md5_row = (await db.execute(stmt)).scalar_one_or_none()
            if md5_row:
                md5_row.status = "failed"
            await db.commit()
            raise HTTPException(status_code=503, detail=f"异步任务入队失败，请检查 Redis/Celery 状态: {e}")

        logger.info(f"【异步入库】任务已入队 task_id={task_id}, user={user_id}, file={filename}, md5={md5_hex}")
        return {
            "task_id": task_id,
            "md5": md5_hex,
            "filename": filename,
            "status": "pending",
            "message": f"文件 {filename} 已提交异步解析队列",
        }

    async def handle_add_vector_single(
        self, file: UploadFile, user_id: str, db: AsyncSession
    ) -> dict:
        """兼容旧版 /knowledge/add/single，底层统一派发至 Celery 异步入库链路"""
        return await self.handle_add_vector_async(file, user_id, db)

    async def handle_add_vector_multiple(
        self, files: list[UploadFile], user_id: str, db: AsyncSession
    ) -> list[dict]:
        """兼容旧版 /knowledge/add/multiple，底层逐一派发至 Celery 异步入库链路"""
        total_size = sum(f.size or 0 for f in files)
        if total_size > MAX_FOLDER_SIZE:
            raise HTTPException(status_code=400, detail="文件总大小不能超过200MB")
        results = []
        for file in files:
            results.append(await self.handle_add_vector_async(file, user_id, db))
        return results

    async def handle_add_vector_multiple_stream(
        self, files: list[UploadFile], user_id: str, db: AsyncSession
    ) -> AsyncGenerator[str, None]:
        """兼容旧版 /knowledge/add/multiple/stream，统一派发 Celery 并推送轻量 SSE 入队事件"""
        total = len(files)
        success_count = 0
        failed_count = 0

        def _sse(payload: dict) -> str:
            return f"event: progress\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        yield _sse({"event_type": "start", "total_files": total, "message": "开始提交异步解析队列...", "progress": 0})

        for idx, file in enumerate(files, start=1):
            try:
                res = await self.handle_add_vector_async(file, user_id, db)
                success_count += 1
                yield _sse(
                    {
                        "event_type": "completed",
                        "file_index": idx,
                        "total_files": total,
                        "filename": res["filename"],
                        "task_id": res["task_id"],
                        "md5": res["md5"],
                        "step": "queued",
                        "message": res["message"],
                        "progress": int(idx / max(1, total) * 100),
                        "success_count": success_count,
                        "failed_count": failed_count,
                    }
                )
            except HTTPException as exc:
                failed_count += 1
                yield _sse(
                    {
                        "event_type": "error",
                        "file_index": idx,
                        "total_files": total,
                        "filename": file.filename,
                        "message": str(exc.detail),
                        "error_message": str(exc.detail),
                        "progress": int(idx / max(1, total) * 100),
                        "success_count": success_count,
                        "failed_count": failed_count,
                    }
                )

        yield _sse(
            {
                "event_type": "finish",
                "total_files": total,
                "success_count": success_count,
                "failed_count": failed_count,
                "message": f"批量入队完成：成功 {success_count}，失败 {failed_count}",
                "progress": 100,
            }
        )

    async def handle_get_task_status(self, task_id: str, user_id: str, db: AsyncSession) -> dict:
        stmt = select(DocumentTask).where(DocumentTask.task_id == task_id, DocumentTask.user_id == user_id)
        task = (await db.execute(stmt)).scalar_one_or_none()
        if not task:
            raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")
        return self._task_to_dict(task)

    async def handle_list_tasks(self, user_id: str, db: AsyncSession, limit: int = 20) -> list[dict]:
        stmt = (
            select(DocumentTask)
            .where(DocumentTask.user_id == user_id)
            .order_by(DocumentTask.created_at.desc())
            .limit(limit)
        )
        return [self._task_to_dict(t) for t in (await db.execute(stmt)).scalars().all()]

    async def handle_get_graph_stats(self, user_id: str) -> dict:
        return await asyncio.to_thread(user_graph_store.get_stats, user_id)

    async def handle_query_graph_subgraph(self, user_id: str, query: str, hops: int = 1) -> dict:
        result = await asyncio.to_thread(user_graph_store.query_subgraph, user_id, query, hops)
        return {"query": query, **result}

    async def clean_user_upload(self, user_id: str) -> None:
        await self.store.delete_user_documents(user_id)

    async def handle_clear_user_md5(self, user_id: str, delete_documents: bool = True) -> None:
        await self.store.delete_user_md5(user_id, delete_documents)

    async def handle_delete_single_md5(
        self, user_id: str, md5_value: str, delete_documents: bool = True
    ) -> bool:
        return await self.store.delete_single_md5(user_id, md5_value, delete_documents)

    async def handle_delete_by_filename(
        self, user_id: str, filename: str, delete_documents: bool = True
    ) -> bool:
        return await self.store.delete_by_filename(user_id, filename, delete_documents)

    async def handle_get_md5_info(self, user_id: str, md5_value: str):
        return await self.store.get_md5_info(user_id, md5_value)

    async def handle_get_all_md5_records(self, user_id: str):
        return await self.store.get_all_md5_records(user_id)

    async def handle_get_user_knowledge(self, user_id: str) -> list:
        return await self.store.get_user_documents(user_id)

    async def handle_get_document_detail(self, user_id: str, filename: str) -> dict:
        document = await self.store.get_document_detail(user_id, filename)
        if not document:
            raise HTTPException(status_code=404, detail=f"文档 {filename} 不存在")
        return document

    async def handle_get_document_chunks(self, user_id: str, filename: str) -> dict:
        chunks = await self.store.get_document_chunks(user_id, filename)
        if chunks["total_chunks"] == 0:
            raise HTTPException(status_code=404, detail=f"文档 {filename} 不存在或没有切片")
        return chunks

    async def handle_get_batch_images(self, user_id: str, md5: str) -> dict:
        image_dir = os.path.join(get_data_path(), "extracted_images", user_id, md5)
        if not os.path.isdir(image_dir):
            return {"md5": md5, "images": {}}

        images = {}
        try:
            for filename in sorted(os.listdir(image_dir)):
                filepath = os.path.join(image_dir, filename)
                if not os.path.isfile(filepath):
                    continue
                _, ext = os.path.splitext(filename)
                mime = IMAGE_MIME_MAP.get(ext.lower(), "application/octet-stream")
                with open(filepath, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("utf-8")
                images[filename] = f"data:{mime};base64,{b64}"
        except Exception as e:
            logger.error(f"【知识库】读取批量图片失败: {e}")
            raise HTTPException(status_code=500, detail=f"读取图片失败: {e}")

        return {"md5": md5, "images": images}


def get_knowledge_service() -> KnowledgeService:
    return KnowledgeService()
