"""
统一 ChromaDB 客户端工厂：
- CHROMA_MODE=http 时连接独立 ChromaDB 容器（chromadb.HttpClient）
- CHROMA_MODE=local 时使用本地持久化目录（persist_directory）
供 rag_collection 与 notes_collection 共用，消除重复初始化。
"""

import os

from langchain_chroma import Chroma

from app.core.logger_handler import logger
from app.utils.config import chroma_config
from app.utils.path_tool import get_abstract_path


def create_chroma_store(collection_name: str, embedding_function) -> Chroma:
    mode = os.getenv("CHROMA_MODE", "local").lower()
    if mode == "http":
        import chromadb

        host = os.getenv("CHROMA_HOST", "localhost")
        port = int(os.getenv("CHROMA_PORT", "8000"))
        logger.info(f"【ChromaDB】使用 HTTP 模式连接 {host}:{port} collection={collection_name}")
        client = chromadb.HttpClient(host=host, port=port)
        return Chroma(
            collection_name=collection_name,
            embedding_function=embedding_function,
            client=client,
        )

    persist_dir = get_abstract_path(chroma_config["persist_directory"])
    return Chroma(
        collection_name=collection_name,
        embedding_function=embedding_function,
        persist_directory=persist_dir,
    )
