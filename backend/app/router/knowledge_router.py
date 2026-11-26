import os

from fastapi import Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.routing import APIRouter
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.rate_limit import rate_limit
from app.core.success_response import success_response
from app.db.db_config import get_db
from app.router.knowledge_service import KnowledgeService, get_knowledge_service
from app.schemas.models import (
    AsyncUploadResponse,
    DocumentChunksResponse,
    DocumentTaskListResponse,
    DocumentTaskResponse,
    GraphStatsResponse,
    GraphSubgraphResponse,
    KnowledgeDocumentDetail,
    KnowledgeListResponse,
    MD5ListResponse,
    MD5Record,
)
from app.utils.auth_utils import get_current_user_id

# 图片相关工具：定位存储目录，构建文件路径
from app.utils.image_extractor import get_image_storage_dir

knowledge_router = APIRouter(prefix="/knowledge", tags=["knowledge"])


@knowledge_router.post("/add/single")
async def add_vector_single(
        file: UploadFile = File(...),
        user_id: str = Depends(get_current_user_id),
        db: AsyncSession = Depends(get_db),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service),
        _: None = Depends(rate_limit(limit=5, window=60))
):
    """上传单文件（统一派发至 Celery 异步解析、MD5 去重与 GraphRAG 队列）"""
    result = await knowledge_service.handle_add_vector_single(file, user_id, db)
    return success_response(message=result["message"], data=result)


@knowledge_router.post("/add/multiple")
async def add_vector_multiple(
        files: list[UploadFile] = File(..., description="要上传的文件列表，支持PDF/DOCX/PPTX/MD/TXT"),
        user_id: str = Depends(get_current_user_id),
        db: AsyncSession = Depends(get_db),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service),
        _: None = Depends(rate_limit(limit=3, window=60))
):
    """上传多文件（统一派发至 Celery 异步解析队列）"""
    results = await knowledge_service.handle_add_vector_multiple(files, user_id, db)
    return success_response(message=f"已提交 {len(results)} 个文件至异步解析队列", data={"tasks": results})


@knowledge_router.post("/add/multiple/stream")
async def add_vector_multiple_stream(
        files: list[UploadFile] = File(..., description="要上传的文件列表，仅支持PDF、TXT、MD、PPTX、DOCX格式"),
        user_id: str = Depends(get_current_user_id),
        db: AsyncSession = Depends(get_db),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service),
        _: None = Depends(rate_limit(limit=3, window=60))
):
    """上传多个文件，统一派发 Celery 异步队列并流式返回入队结果"""
    return StreamingResponse(
        knowledge_service.handle_add_vector_multiple_stream(files, user_id, db),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*"
        }
    )


@knowledge_router.delete("/clean")
async def clean_user_vectors(user_id: str = Depends(get_current_user_id), knowledge_service: KnowledgeService = Depends(get_knowledge_service)):
    """删除用户上传的所有向量"""
    await knowledge_service.clean_user_upload(user_id)
    return success_response(message="已成功删除用户上传的所有向量")


@knowledge_router.delete("/md5/clear")
async def clear_user_md5(
        delete_documents: bool = True,
        user_id: str = Depends(get_current_user_id),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service)
):
    """
    清空用户的MD5记录
    :param delete_documents: 是否同时删除知识库文档（默认True）
    """
    await knowledge_service.handle_clear_user_md5(user_id, delete_documents)
    if delete_documents:
        return success_response(message="已成功清空用户的MD5记录和知识库文档")
    else:
        return success_response(message="已成功清空用户的MD5记录（保留知识库文档）")


@knowledge_router.delete("/md5/delete/{md5_value}")
async def delete_single_md5(
        md5_value: str,
        delete_documents: bool = True,
        user_id: str = Depends(get_current_user_id),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service)
):
    """
    删除单个MD5记录及其对应的知识库内容
    :param md5_value: 要删除的MD5值
    :param delete_documents: 是否同时删除知识库文档（默认True）
    """
    success = await knowledge_service.handle_delete_single_md5(user_id, md5_value, delete_documents)
    if success:
        if delete_documents:
            return success_response(message=f"已成功删除MD5记录 {md5_value} 及其对应的知识库文档")
        else:
            return success_response(message=f"已成功删除MD5记录 {md5_value}（保留知识库文档）")
    else:
        raise HTTPException(status_code=404, detail=f"MD5记录 {md5_value} 不存在")


@knowledge_router.delete("/delete/filename")
async def delete_by_filename(
        filename: str,
        delete_documents: bool = True,
        user_id: str = Depends(get_current_user_id),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service)
):
    """
    通过文件名删除MD5记录及其对应的知识库文档
    :param filename: 要删除的文件名
    :param delete_documents: 是否同时删除知识库文档（默认True）
    """
    success = await knowledge_service.handle_delete_by_filename(user_id, filename, delete_documents)
    if success:
        if delete_documents:
            return success_response(message=f"已成功删除文件 {filename} 的MD5记录及其对应的知识库文档")
        else:
            return success_response(message=f"已成功删除文件 {filename} 的MD5记录（保留知识库文档）")
    else:
        raise HTTPException(status_code=404, detail=f"文件 {filename} 不存在")


@knowledge_router.get("/md5/list", response_model=MD5ListResponse)
async def get_all_md5_records(
        user_id: str = Depends(get_current_user_id),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service),
        _: None = Depends(rate_limit(limit=10, window=60))
):
    """获取用户的所有MD5记录"""
    records = await knowledge_service.handle_get_all_md5_records(user_id)
    return success_response(data=MD5ListResponse(
        records=records,
        total_count=len(records)
    ))


@knowledge_router.get("/md5/{md5_value}", response_model=MD5Record)
async def get_md5_info(
        md5_value: str,
        user_id: str = Depends(get_current_user_id),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service),
        _: None = Depends(rate_limit(limit=10, window=60))
):
    """
    获取MD5对应的文档信息
    :param md5_value: MD5值
    """
    md5_info = await knowledge_service.handle_get_md5_info(user_id, md5_value)
    if md5_info:
        return success_response(data=md5_info)
    else:
        raise HTTPException(status_code=404, detail=f"MD5记录 {md5_value} 不存在")


@knowledge_router.get("/list", response_model=KnowledgeListResponse)
async def get_user_knowledge_list(
        user_id: str = Depends(get_current_user_id),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service),
        _: None = Depends(rate_limit(limit=10, window=60))
):
    """获取用户的知识库文档列表"""
    documents = await knowledge_service.handle_get_user_knowledge(user_id)
    return success_response(data=KnowledgeListResponse(
        documents=documents,
        total_count=len(documents)
    ))


@knowledge_router.get("/detail", response_model=KnowledgeDocumentDetail)
async def get_document_detail(
        filename: str,
        user_id: str = Depends(get_current_user_id),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service),
        _: None = Depends(rate_limit(limit=10, window=60))
):
    """获取文档详情内容"""
    document = await knowledge_service.handle_get_document_detail(user_id, filename)
    return success_response(data=document)


@knowledge_router.get("/chunks", response_model=DocumentChunksResponse)
async def get_document_chunks(
        filename: str,
        user_id: str = Depends(get_current_user_id),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service),
        _: None = Depends(rate_limit(limit=10, window=60))
):
    """获取文档切片信息"""
    chunks = await knowledge_service.handle_get_document_chunks(user_id, filename)
    return success_response(data=chunks)


# 图片服务端点：提供 PDF 中提取的原始图片的访问入口。
# 图片本身存储在服务器文件系统中，不直接对外暴露路径，而是通过此 API 做鉴权后返回。
# 这对安全性很重要——用户必须持有有效 JWT token 才能访问自己的图片。
@knowledge_router.get("/image/{md5}/{filename}")
async def serve_knowledge_image(
        md5: str,
        filename: str,
        user_id: str = Depends(get_current_user_id),
):
    """
    返回PDF中提取的原始图片（需JWT鉴权）
    图片存储在 data/extracted_images/{user_id}/{md5}/{filename}
    """
    image_dir = get_image_storage_dir(user_id, md5)
    image_path = os.path.join(image_dir, filename)

    if not os.path.exists(image_path):
        raise HTTPException(status_code=404, detail="图片不存在")

    # 根据文件扩展名设置正确的 Content-Type，确保浏览器正确渲染图片
    ext = os.path.splitext(filename)[1].lower()
    media_type_map = {
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.tiff': 'image/tiff',
        '.tif': 'image/tiff',
        '.bmp': 'image/bmp',
        '.gif': 'image/gif',
        '.webp': 'image/webp',
    }
    media_type = media_type_map.get(ext, 'application/octet-stream')
    return FileResponse(image_path, media_type=media_type)


# 批量图片获取接口：一次性拿到某个文档的所有图片，前端缓存后按需展示。
# 使用 base64 编码嵌入 JSON 中，减少前端的 HTTP 请求次数（尤其适合移动端）。
@knowledge_router.get("/images/all/{md5}")
async def serve_batch_images(
        md5: str,
        user_id: str = Depends(get_current_user_id),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service),
        _: None = Depends(rate_limit(limit=10, window=60))
):
    """返回指定PDF的所有图片（单次请求，JSON + base64）"""
    result = await knowledge_service.handle_get_batch_images(user_id, md5)
    return success_response(data=result)


@knowledge_router.post("/add/async", response_model=AsyncUploadResponse)
async def add_vector_async(
        file: UploadFile = File(..., description="支持 PDF、DOCX、PPTX、MD、TXT，异步解析并构建 GraphRAG"),
        user_id: str = Depends(get_current_user_id),
        db: AsyncSession = Depends(get_db),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service),
        _: None = Depends(rate_limit(limit=10, window=60)),
):
    """
    异步上传文档：
    1. 计算文件内容 MD5 并按 (user_id, md5) 联合去重
    2. 投递 Celery 异步解析（PDF多模态视觉/Word/PPTX）、向量化入库与 NetworkX 图谱构建
    3. 立即返回 task_id，前端通过 GET /knowledge/task/{task_id} 轮询状态
    """
    result = await knowledge_service.handle_add_vector_async(file, user_id, db)
    return success_response(message=result["message"], data=result)


@knowledge_router.get("/task/{task_id}", response_model=DocumentTaskResponse)
async def get_document_task_status(
        task_id: str,
        user_id: str = Depends(get_current_user_id),
        db: AsyncSession = Depends(get_db),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    """查询异步文档入库任务状态（进度、切片数、图谱实体/关系数及回滚错误信息）"""
    task_info = await knowledge_service.handle_get_task_status(task_id, user_id, db)
    return success_response(data=task_info)


@knowledge_router.get("/tasks", response_model=DocumentTaskListResponse)
async def list_document_tasks(
        limit: int = Query(20, ge=1, le=100),
        user_id: str = Depends(get_current_user_id),
        db: AsyncSession = Depends(get_db),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    """查询当前用户的异步入库任务列表"""
    tasks = await knowledge_service.handle_list_tasks(user_id, db, limit=limit)
    return success_response(data={"tasks": tasks, "total_count": len(tasks)})


@knowledge_router.get("/graph/stats", response_model=GraphStatsResponse)
async def get_user_graph_stats(
        user_id: str = Depends(get_current_user_id),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    """获取当前用户 NetworkX 轻量知识图谱统计信息"""
    stats = await knowledge_service.handle_get_graph_stats(user_id)
    return success_response(data=stats)


@knowledge_router.get("/graph/subgraph", response_model=GraphSubgraphResponse)
async def query_user_graph_subgraph(
        q: str = Query(..., description="查询文本或实体关键词"),
        hops: int = Query(1, ge=1, le=3),
        user_id: str = Depends(get_current_user_id),
        knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    """按查询文本检索当前用户的 k-hop 实体关系子图"""
    subgraph = await knowledge_service.handle_query_graph_subgraph(user_id, q, hops=hops)
    return success_response(data=subgraph)
