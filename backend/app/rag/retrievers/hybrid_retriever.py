"""
混合召回检索器（BM25 稀疏检索 + ChromaDB 向量稠密检索 + RRF 倒数排名融合）。
- 严格按 user_id 隔离
- 支持中英文双语分词，提升中文关键词 BM25 召回精度
- 单路检索异常时自动平滑降级到另一路，保障高可用
"""

import asyncio
import hashlib
import os
import re
from typing import Any

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import AsyncCallbackManagerForRetrieverRun, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from app.core.logger_handler import logger
from app.utils.config import chroma_config

from .empty_retriever import EmptyRetriever

_EN_NUM_PATTERN = re.compile(r"[A-Za-z0-9_.\-]+")
_ZH_SEQ_PATTERN = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_bilingual(text: str) -> list[str]:
    """
    轻量中英文混合分词器（无需额外分词依赖）：
    - 英文/数字按词切分并转小写
    - 连续中文按单字 + 二元词组（bigram）切分，兼顾精确词与短语匹配
    """
    if not text:
        return []
    tokens: list[str] = []
    for word in _EN_NUM_PATTERN.findall(text):
        tokens.append(word.lower())
    for seq in _ZH_SEQ_PATTERN.findall(text):
        tokens.extend(list(seq))
        if len(seq) >= 2:
            tokens.extend(seq[i : i + 2] for i in range(len(seq) - 1))
    return tokens


def _doc_dedup_key(doc: Document) -> str:
    """生成用于 RRF 去重的文档唯一键"""
    md5 = doc.metadata.get("md5")
    chunk_id = doc.metadata.get("chunk_id")
    if md5 and chunk_id:
        return f"{md5}:{chunk_id}"
    normalized = (doc.page_content or "").strip()
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[str, list[Document]]],
    weights: list[float] | None = None,
    k: int = 60,
    top_n: int | None = None,
) -> list[Document]:
    """
    加权倒数排名融合（Reciprocal Rank Fusion, RRF）：
    score(d) = sum_i( weight_i / (k + rank_i(d)) )

    :param ranked_lists: [(source_name, [Document, ...]), ...]
    :param weights: 各路检索器权重（默认等权 1.0）
    :param k: RRF 平滑常数（行业标准默认 60）
    :param top_n: 融合后截断数量（None 表示返回全部）
    :return: 按 RRF 分数降序排列的去重 Document 列表
    """
    if not ranked_lists:
        return []

    effective_weights = weights if weights and len(weights) == len(ranked_lists) else [1.0] * len(ranked_lists)
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}
    sources_map: dict[str, set[str]] = {}

    for (source_name, docs), weight in zip(ranked_lists, effective_weights):
        for rank, doc in enumerate(docs, start=1):
            key = _doc_dedup_key(doc)
            scores[key] = scores.get(key, 0.0) + (weight / (k + rank))
            if key not in doc_map:
                doc_map[key] = Document(
                    page_content=doc.page_content,
                    metadata=dict(doc.metadata or {}),
                )
                sources_map[key] = set()
            sources_map[key].add(source_name)

    sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    if top_n is not None:
        sorted_keys = sorted_keys[:top_n]

    fused: list[Document] = []
    for key in sorted_keys:
        doc = doc_map[key]
        doc.metadata["rrf_score"] = round(scores[key], 6)
        doc.metadata["retrieval_sources"] = sorted(sources_map[key])
        fused.append(doc)
    return fused


class RRFHybridRetriever(BaseRetriever):
    """基于 RRF 的混合检索器，内置单路异常隔离与平滑降级"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_retriever: Any
    bm25_retriever: Any = None
    weights: list[float] = [0.5, 0.5]
    rrf_k: int = 60
    top_k: int = 5

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        ranked_lists: list[tuple[str, list[Document]]] = []
        used_weights: list[float] = []

        try:
            vec_docs = self.vector_retriever.invoke(query)
            ranked_lists.append(("vector", vec_docs))
            used_weights.append(self.weights[0])
        except Exception as e:
            logger.warning(f"【混合召回降级】向量检索异常，降级为仅 BM25 检索: {e}")

        if self.bm25_retriever is not None:
            try:
                bm25_docs = self.bm25_retriever.invoke(query)
                ranked_lists.append(("bm25", bm25_docs))
                used_weights.append(self.weights[1] if len(self.weights) > 1 else 0.5)
            except Exception as e:
                logger.warning(f"【混合召回降级】BM25 检索异常，降级为仅向量检索: {e}")

        if not ranked_lists:
            return []
        return reciprocal_rank_fusion(ranked_lists, weights=used_weights, k=self.rrf_k, top_n=self.top_k)

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        async def _run_vector():
            return await self.vector_retriever.ainvoke(query)

        async def _run_bm25():
            if self.bm25_retriever is None:
                return None
            return await asyncio.to_thread(self.bm25_retriever.invoke, query)

        vec_res, bm25_res = await asyncio.gather(
            _run_vector(), _run_bm25(), return_exceptions=True
        )

        ranked_lists: list[tuple[str, list[Document]]] = []
        used_weights: list[float] = []

        if isinstance(vec_res, Exception):
            logger.warning(f"【混合召回降级】向量检索异常，尝试仅使用 BM25 结果: {vec_res}")
        elif vec_res:
            ranked_lists.append(("vector", vec_res))
            used_weights.append(self.weights[0])

        if isinstance(bm25_res, Exception):
            logger.warning(f"【混合召回降级】BM25 检索异常，尝试仅使用向量结果: {bm25_res}")
        elif bm25_res:
            ranked_lists.append(("bm25", bm25_res))
            used_weights.append(self.weights[1] if len(self.weights) > 1 else 0.5)

        if not ranked_lists:
            return []
        return reciprocal_rank_fusion(ranked_lists, weights=used_weights, k=self.rrf_k, top_n=self.top_k)


class HybridRetriever:
    """混合检索器工厂（BM25 + ChromaDB 向量检索 + RRF 融合）"""

    def __init__(self, vectors_store: Chroma):
        self.vectors_store = vectors_store
        self.rrf_k = int(os.getenv("RRF_K", "60"))

    async def get_bm25_retriever(self, user_id: str = None, k: int | None = None):
        """获取按 user_id 隔离的中英文 BM25 检索器"""
        if not user_id:
            return None

        top_k = k or chroma_config["k"]
        all_docs_result = await asyncio.to_thread(
            self.vectors_store.get,
            include=["documents", "metadatas"],
            where={"user_id": user_id},
        )
        documents = []
        for i, doc_content in enumerate(all_docs_result.get("documents", [])):
            metadata = all_docs_result["metadatas"][i] if i < len(all_docs_result.get("metadatas", [])) else {}
            documents.append(Document(page_content=doc_content, metadata=metadata))

        if documents:
            return BM25Retriever.from_documents(
                documents=documents,
                k=top_k,
                preprocess_func=tokenize_bilingual,
            )
        return None

    async def _get_all_documents(self) -> list[Document]:
        """获取向量库中的所有文档"""
        all_docs = await asyncio.to_thread(
            self.vectors_store.get,
            include=["documents", "metadatas"],
        )
        documents = []
        for i, doc in enumerate(all_docs.get("documents", [])):
            metadata = all_docs["metadatas"][i] if i < len(all_docs.get("metadatas", [])) else {}
            documents.append(Document(page_content=doc, metadata=metadata))
        return documents

    async def get_retriever(
        self,
        query: str = None,
        user_id: str = None,
        *,
        use_hybrid: bool = True,
        top_k: int | None = None,
    ) -> BaseRetriever:
        """
        获取用户级隔离的检索器：
        - use_hybrid=True：返回 BM25 + ChromaDB RRF 混合检索器
        - use_hybrid=False：返回基线纯向量检索器（便于评测对比与降级）
        """
        if not user_id:
            return EmptyRetriever()

        k = top_k or chroma_config["k"]
        filter_dict = {"user_id": user_id}
        vector_retriever = self.vectors_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k, "filter": filter_dict},
        )

        if not use_hybrid:
            return vector_retriever

        try:
            bm25_retriever = await self.get_bm25_retriever(user_id, k=k)
        except Exception as e:
            logger.warning(f"【混合召回降级】构建 BM25 索引失败，降级为纯向量检索: {e}")
            return vector_retriever

        if bm25_retriever:
            weights = await self.get_dynamic_weights(query)
            return RRFHybridRetriever(
                vector_retriever=vector_retriever,
                bm25_retriever=bm25_retriever,
                weights=weights,
                rrf_k=self.rrf_k,
                top_k=k,
            )
        return vector_retriever

    @staticmethod
    async def get_dynamic_weights(query: str = None):
        """
        根据查询动态调整权重
        :param query: 查询语句
        :return: 权重列表 [向量检索权重, BM25检索权重]
        """
        default_vector_weight = 0.5
        default_bm25_weight = 0.5

        if not query:
            return [default_vector_weight, default_bm25_weight]

        query_length = len(query)
        query_words = len(query.split())

        if query_length > 50:
            vector_weight = 0.7
            bm25_weight = 0.3
        elif query_length < 20:
            vector_weight = 0.3
            bm25_weight = 0.7
        else:
            vector_weight = default_vector_weight
            bm25_weight = default_bm25_weight

        if query_words > 0:
            word_density = query_words / query_length
            if word_density > 0.1:
                bm25_weight = min(bm25_weight + 0.1, 0.7)
                vector_weight = max(vector_weight - 0.1, 0.3)

        return [vector_weight, bm25_weight]
