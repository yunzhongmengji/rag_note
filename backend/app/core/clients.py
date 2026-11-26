"""
全局客户端单例注册中心：
统一管理 LLM、Embedding、Vision 与 CrossEncoder(ReorderService) 单例，
避免 FastAPI 主进程、Celery Worker 与业务 Service 各自重复实例化模型导致显存/内存翻倍。
"""

import threading

_lock = threading.RLock()
_chat_model = None
_embed_model = None
_vision_model = None
_reorder_service = None


def get_chat_model():
    global _chat_model
    if _chat_model is None:
        with _lock:
            if _chat_model is None:
                from app.utils.factory import ChatModelFactory

                _chat_model = ChatModelFactory().generator()
    return _chat_model


def get_embed_model():
    global _embed_model
    if _embed_model is None:
        with _lock:
            if _embed_model is None:
                from app.utils.factory import EmbedModelFactory

                _embed_model = EmbedModelFactory().generator()
    return _embed_model


def get_vision_model():
    global _vision_model
    if _vision_model is None:
        with _lock:
            if _vision_model is None:
                from app.utils.factory import VisionModelFactory

                _vision_model = VisionModelFactory().generator()
    return _vision_model


def get_reorder_service():
    global _reorder_service
    if _reorder_service is None:
        with _lock:
            if _reorder_service is None:
                from app.rag.reorder_service import ReorderService

                _reorder_service = ReorderService()
    return _reorder_service
