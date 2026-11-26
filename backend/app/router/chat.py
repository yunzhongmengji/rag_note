import uuid

from fastapi import Depends
from fastapi.responses import StreamingResponse
from fastapi.routing import APIRouter

from app.agent.graph import stream_langgraph_agent, stream_langgraph_resume
from app.core.rate_limit import rate_limit
from app.core.success_response import success_response
from app.router.chat_service import ChatService, get_router_service
from app.schemas.models import (
    ConfirmActionRequest,
    QueryRequest,
    RAGRequest,
    RAGResponse,
    ReorderRequest,
    ReorderResponse,
    SessionCreateRequest,
    SessionCreateResponse,
    SessionResponse,
)
from app.utils.auth_utils import get_current_user_id

chat_router = APIRouter(prefix="/chat", tags=["chat"])


@chat_router.post("/session/create", response_model=SessionCreateResponse)
async def create_session(
    request: SessionCreateRequest | None = None,
    user_id: str = Depends(get_current_user_id),
    router_service: ChatService = Depends(get_router_service),
):
    """创建新的对话会话（严格绑定当前登录用户 user_id）"""
    session_id = str(uuid.uuid4())
    title = (request.title if request and request.title else "新的对话").strip()
    await router_service.handle_get_session(session_id, user_id)
    return success_response(
        message="会话创建成功",
        data=SessionCreateResponse(session_id=session_id, user_id=user_id, title=title),
    )


@chat_router.post("/agent/query/stream")
async def query_stream(
    request: QueryRequest,
    user_id: str = Depends(get_current_user_id),
    _: None = Depends(rate_limit(limit=10, window=60, scope="agent_stream")),
):
    """
    基于 LangGraph 状态图的流式问答接口（SSE）：
    - 意图路由（知识问答/笔记整理/间隔复习/写作辅助）
    - 双源检索（混合向量 + NetworkX 图谱）
    - 敏感操作触发 interrupt 并推送人工确认事件
    """
    session_id = request.session_id or str(uuid.uuid4())

    return StreamingResponse(
        stream_langgraph_agent(request.query, session_id, user_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@chat_router.post("/agent/confirm/stream")
async def confirm_agent_action_stream(
    request: ConfirmActionRequest,
    user_id: str = Depends(get_current_user_id),
    _: None = Depends(rate_limit(limit=10, window=60, scope="agent_confirm")),
):
    """
    人工确认（Human-in-the-loop）恢复执行接口（SSE）：
    前端在收到 type=interrupt 事件后，携带 session_id 与 approved=true/false 调用此接口恢复 LangGraph 状态图。
    """
    return StreamingResponse(
        stream_langgraph_resume(
            session_id=request.session_id,
            user_id=user_id,
            approved=request.approved,
            feedback=request.feedback,
            modified_title=request.modified_title,
            modified_content=request.modified_content,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


'''定义一个纯 RAG 查询接口。
用户发来 query。
后端先检查用户身份，并做限流。
FastAPI 自动创建一个 ChatService。
然后调用 ChatService.handle_rag_query(query, user_id)。
这个方法内部会创建 RagService，去用户自己的知识库里检索并生成回答。
最后用统一成功响应格式返回。'''
@chat_router.post("/rag/query", response_model=RAGResponse)
async def query_rag(
        request: RAGRequest,
        user_id: str = Depends(get_current_user_id),
        router_service: ChatService = Depends(get_router_service),
        _: None = Depends(rate_limit(limit=15, window=60))
):
    """RAG检索"""
    response = await router_service.handle_rag_query(request.query, user_id)
    return success_response(data=RAGResponse(response=response))


'''定义一个获取会话历史的接口。
前端把 session_id 放在 URL 里。
后端先检查当前登录用户是谁。
然后调用 ChatService.handle_get_session(session_id, user_id)。
底层会根据 session_id 和 user_id 查询历史记录。
最后返回这个会话的历史消息。'''
@chat_router.get("/session/{session_id}", response_model=SessionResponse)
async def get_session(session_id: str, user_id: str = Depends(get_current_user_id), router_service: ChatService = Depends(get_router_service)):
    """获取会话信息，使用user_id验证"""
    history = await router_service.handle_get_session(session_id, user_id)
    return success_response(data=SessionResponse(session_id=session_id, history=history))


'''定义一个删除会话接口。
前端传入要删除的 session_id。
后端先确认当前用户身份。
然后调用 ChatService.handle_delete_session(session_id, user_id)。
底层按 session_id + user_id 删除会话，避免删到别人的会话。
删除成功后返回成功消息。'''
@chat_router.delete("/session/{session_id}")
async def delete_session(session_id: str, user_id: str = Depends(get_current_user_id), router_service: ChatService = Depends(get_router_service)):
    """删除会话"""
    await router_service.handle_delete_session(session_id, user_id)
    return success_response(message=f"Session {session_id} deleted successfully")


@chat_router.get("/sessions")
async def get_all_sessions(
    user_id: str = Depends(get_current_user_id),
    router_service: ChatService = Depends(get_router_service),
):
    """获取当前登录用户的所有会话列表（严格按 user_id 隔离）"""
    sessions = await router_service.handle_get_user_sessions(user_id, user_id)
    return success_response(data={"sessions": sessions})


@chat_router.get("/sessions/{user_id}")
async def get_user_sessions(
    user_id: str,
    current_user_id: str = Depends(get_current_user_id),
    router_service: ChatService = Depends(get_router_service),
):
    """获取用户所有会话列表"""
    session_ids = await router_service.handle_get_user_sessions(user_id, current_user_id)
    return success_response(data={"sessions": session_ids})


@chat_router.post("/reorder", response_model=ReorderResponse)
async def reorder_documents(
    request: ReorderRequest,
    user_id: str = Depends(get_current_user_id),
    router_service: ChatService = Depends(get_router_service),
    _: None = Depends(rate_limit(limit=20, window=60, scope="reorder")),
):
    """文档重排序接口（需 JWT 鉴权与 Redis Lua 限流）"""
    sorted_docs = await router_service.handle_reorder(request.query, request.documents)
    return success_response(data=ReorderResponse(documents=sorted_docs))
