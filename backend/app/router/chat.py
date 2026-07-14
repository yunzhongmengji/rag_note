import uuid

from fastapi import Depends
from fastapi.responses import StreamingResponse
from fastapi.routing import APIRouter

from app.agent.agent import get_agent_stream_response
from app.core.rate_limit import rate_limit
from app.core.success_response import success_response
from app.router.chat_service import ChatService, get_router_service
from app.schemas.models import QueryRequest, RAGRequest, RAGResponse, ReorderRequest, ReorderResponse, SessionResponse
from app.utils.auth_utils import get_current_user_id

chat_router = APIRouter(prefix="/chat", tags=["chat"])

'''
定义一个聊天接口。
用户发来 query 和可选 session_id。
后端先检查用户身份，并做限流。
如果没有 session_id，就新建一个。
然后调用 Agent 流式生成回答。
最后用 SSE 方式返回给前端。
'''
@chat_router.post("/agent/query/stream")
async def query_stream(
        request: QueryRequest,
        user_id: str = Depends(get_current_user_id),
        _: None = Depends(rate_limit(limit=10, window=60))
):
    """查询Agent流式响应"""
    session_id = request.session_id or str(uuid.uuid4())

    return StreamingResponse(
        get_agent_stream_response(request.query, session_id, user_id),
        media_type="text/event-stream", #声明这是SSE流
        headers={
            "Cache-Control": "no-cache", #禁止缓存，不要使用本地缓存，找后端要最新的
            "Connection": "keep-alive" #保持长连接
        }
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


'''定义一个获取所有 session_id 的接口。
FastAPI 创建 ChatService。
调用 handle_get_all_sessions()。
返回系统里所有会话 ID。'''
@chat_router.get("/sessions")
async def get_all_sessions(router_service: ChatService = Depends(get_router_service)):
    """获取所有会话ID"""
    session_ids = await router_service.handle_get_all_sessions()
    return success_response(data={"sessions": session_ids})


'''定义一个获取某个用户会话列表的接口。
URL 里传 user_id。
后端通过 JWT 得到当前登录用户 current_user_id。
然后调用 ChatService.handle_get_user_sessions(user_id, current_user_id)。
在 service 里会检查：URL 里的 user_id 是否等于当前登录用户。
如果不是本人，就返回 403 Forbidden。
如果是本人，就返回这个用户的会话列表。'''
@chat_router.get("/sessions/{user_id}")
async def get_user_sessions(
    user_id: str,
    current_user_id: str = Depends(get_current_user_id),
    router_service: ChatService = Depends(get_router_service),
):
    """获取用户所有会话ID"""
    session_ids = await router_service.handle_get_user_sessions(user_id, current_user_id)
    return success_response(data={"sessions": session_ids})


'''定义一个重排序接口。
用户传入一个 query 和一组 documents。
后端先做限流。
然后调用 ChatService.handle_reorder(query, documents)。
底层会用 reranker 对这些文档重新打分排序。
最后返回排序后的文档列表。'''
@chat_router.post("/reorder", response_model=ReorderResponse)
async def reorder_documents(
        request: ReorderRequest,
        router_service: ChatService = Depends(get_router_service),
        _: None = Depends(rate_limit(limit=20, window=60))
):
    """使用Ollama本地的嵌入模型对文档进行中文重排序"""
    sorted_docs = await router_service.handle_reorder(request.query, request.documents)
    return success_response(data=ReorderResponse(documents=sorted_docs))
