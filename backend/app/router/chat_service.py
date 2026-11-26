"""
对话与检索路由服务层（已清理旧版 AgentExecutor 死方法，复用全局 ReorderService 单例）。
"""

from typing import Any

from fastapi import HTTPException

from app.core.clients import get_reorder_service
from app.core.logger_handler import logger
from app.rag.rag_service import RagService
from app.services import session_manager as sm


class ChatService:
    """路由服务层，处理 RAG 查询、会话管理与重排序业务逻辑"""

    async def handle_rag_query(self, query: str, user_id: str) -> str:
        rag_service = RagService(user_id)
        return await rag_service.rag_summary(query)

    async def handle_get_session(self, session_id: str, user_id: str) -> list[tuple[str, str]]:
        return await sm.session_manager.get_history(session_id, user_id)

    async def handle_delete_session(self, session_id: str, user_id: str) -> None:
        await sm.session_manager.clear_session(session_id, user_id)

    async def handle_get_all_sessions(self) -> list[str]:
        return await sm.session_manager.get_all_session_ids()

    async def handle_get_user_sessions(self, user_id: str, current_user_id: str) -> list[dict]:
        if user_id != current_user_id:
            raise HTTPException(status_code=403, detail="Forbidden")
        return await sm.session_manager.get_user_sessions(user_id)

    async def handle_reorder(self, query: str, documents: list[str]) -> list[dict[str, Any]]:
        try:
            result = await get_reorder_service().reorder_documents(query, documents)
            if result["success"]:
                return result["documents"]
            logger.warning(f"【重排序降级】{result.get('error')}")
            return [{"document": doc, "similarity": 0.0} for doc in documents]
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"重排序过程中出错: {str(e)}")


def get_router_service() -> ChatService:
    return ChatService()
