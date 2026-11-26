"""
RAG 核心检索与摘要编排服务：
- HyDE（可开关 + 超时/异常降级为原查询）
- BM25 + ChromaDB 向量混合召回（RRF 倒数排名融合）
- 笔记向量召回 + NetworkX 用户图谱子图召回（独立容错降级）
- CrossEncoder 精排（可开关 + 超时/异常平滑降级为 RRF 原序）
"""

import asyncio
import os

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langsmith import traceable

from app.core.background_init import init_manager
from app.core.logger_handler import logger
from app.core.observability import observability
from app.rag.graph.graph_store import user_graph_store
from app.rag.vector_store import VectorStoreService
from app.utils.prompt_loader import load_prompt


class RagService:
    def __init__(
        self,
        user_id: str = None,
        thinking_callback=None,
        *,
        vector_store=None,
        note_service=None,
        chat_model=None,
        reorder_service=None,
        graph_store=None,
        hyde_enabled: bool | None = None,
        hyde_timeout: float | None = None,
        graph_retrieval_enabled: bool | None = None,
        rerank_enabled: bool | None = None,
    ):
        self.vector_store = vector_store if vector_store is not None else VectorStoreService()
        self.note_service = note_service if note_service is not None else init_manager.note_service
        self.chat_model = chat_model if chat_model is not None else init_manager.chat_model
        self.reorder_service = reorder_service if reorder_service is not None else init_manager.reorder_service
        self.graph_store = graph_store if graph_store is not None else user_graph_store

        self.retriever = None
        self.user_id = user_id
        self.thinking_callback = thinking_callback

        # 阶段 2 可配置开关与超时参数
        self.hyde_enabled = (
            hyde_enabled
            if hyde_enabled is not None
            else os.getenv("HYDE_ENABLED", "true").lower() == "true"
        )
        self.hyde_timeout = (
            hyde_timeout
            if hyde_timeout is not None
            else float(os.getenv("HYDE_TIMEOUT_SECONDS", "8.0"))
        )
        self.graph_retrieval_enabled = (
            graph_retrieval_enabled
            if graph_retrieval_enabled is not None
            else os.getenv("GRAPH_RETRIEVAL_ENABLED", "true").lower() == "true"
        )
        self.graph_hops = int(os.getenv("GRAPH_RETRIEVAL_HOPS", "1"))
        self.rerank_enabled = (
            rerank_enabled
            if rerank_enabled is not None
            else os.getenv("RERANK_ENABLED", "true").lower() == "true"
        )

        # 记录本次检索触发的降级事件，便于可观测性与单测断言
        self.last_degradations: list[str] = []

        self.prompt_text = load_prompt(prompt_type="rag_summary_prompt")
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
        self.chain = self._init_chain() if self.chat_model is not None else None
        self.hyde_prompt_template = PromptTemplate.from_template(load_prompt(prompt_type="hyde_prompt"))

    def _record_degradation(self, stage: str, reason: str) -> None:
        entry = f"[{stage}] {reason}"
        self.last_degradations.append(entry)
        logger.warning(f"【RAG降级】{entry}")

    async def initialize_retriever(
        self, query: str = None, *, use_hybrid: bool = True, top_k: int | None = None
    ):
        """初始化用户级隔离检索器（混合 RRF 或基线纯向量）"""
        weights = await self.vector_store.get_dynamic_weights(query)
        if self.thinking_callback:
            mode_label = "RRF混合召回" if use_hybrid else "纯向量基线"
            await self.thinking_callback({
                "type": "thinking",
                "stage": "retrieval",
                "content": f"初始化检索器（{mode_label}，向量权重: {weights[0]:.1f}, BM25权重: {weights[1]:.1f}）",
                "details": {
                    "mode": mode_label,
                    "vector_weight": weights[0],
                    "bm25_weight": weights[1],
                },
            })
        self.retriever = await self.vector_store.get_retriever(
            query, self.user_id, use_hybrid=use_hybrid, top_k=top_k
        )

    def _init_chain(self):
        return self.prompt_template | self.chat_model | StrOutputParser()

    @traceable
    async def generate_hypothetical_document(
        self, query: str, *, use_hyde: bool | None = None
    ) -> str:
        """
        HyDE 查询扩展（支持开关配置与超时/异常自动降级为原 query）。
        """
        enabled = self.hyde_enabled if use_hyde is None else use_hyde
        if not enabled:
            logger.info("【HyDE】已通过配置关闭（HYDE_ENABLED=false），直接使用原始查询")
            return query

        if self.chat_model is None:
            self._record_degradation("hyde", "chat_model 未初始化，降级为原始查询")
            return query

        try:
            hyde_chain = self.hyde_prompt_template | self.chat_model | StrOutputParser()
            hypothetical_doc = await asyncio.wait_for(
                hyde_chain.ainvoke({"query": query}),
                timeout=self.hyde_timeout,
            )
            if not hypothetical_doc or not hypothetical_doc.strip():
                self._record_degradation("hyde", "HyDE 返回空文本，降级为原始查询")
                return query
            logger.info(f"【HyDE】生成的假设性文档:\n{hypothetical_doc[:200]}")
            return hypothetical_doc
        except TimeoutError:
            self._record_degradation(
                "hyde", f"HyDE 生成超时（>{self.hyde_timeout}s），降级为原始查询"
            )
            return query
        except Exception as e:
            self._record_degradation("hyde", f"HyDE 生成异常（{e}），降级为原始查询")
            return query

    async def retrieve_graph_context(
        self, query: str, *, use_graph: bool | None = None
    ) -> list[Document]:
        """从用户级 NetworkX 轻量知识图谱检索 k-hop 子图三元组，异常时平滑降级为空"""
        enabled = self.graph_retrieval_enabled if use_graph is None else use_graph
        if not enabled or not self.user_id or self.graph_store is None:
            return []

        try:
            subgraph = await asyncio.to_thread(
                self.graph_store.query_subgraph,
                self.user_id,
                query,
                self.graph_hops,
            )
            triples = subgraph.get("triples", [])
            if not triples:
                return []

            graph_text = "知识图谱关联事实：\n" + "\n".join(f"- {t}" for t in triples[:15])
            return [
                Document(
                    page_content=graph_text,
                    metadata={
                        "source_type": "graph",
                        "user_id": self.user_id,
                        "triple_count": len(triples),
                    },
                )
            ]
        except Exception as e:
            self._record_degradation("graph", f"NetworkX 图谱检索失败（{e}），已降级跳过")
            return []

    @traceable
    async def retrieve_document(
        self,
        query: str,
        *,
        use_hyde: bool | None = None,
        use_hybrid: bool = True,
        use_graph: bool | None = None,
        top_k: int | None = None,
    ) -> list[Document]:
        """
        多源召回主入口：
        1. HyDE 查询扩展（可开关 + 超时降级）
        2. 知识库 BM25 + ChromaDB RRF 混合召回（或纯向量基线）
        3. 用户笔记库语义召回（独立容错）
        4. 用户 NetworkX 图谱子图召回（独立容错降级）
        """
        self.last_degradations = []
        if not self.user_id:
            logger.warning("【RAG】user_id 为空，不进行任何检索")
            return []

        try:
            await self.initialize_retriever(query, use_hybrid=use_hybrid, top_k=top_k)

            effective_hyde = self.hyde_enabled if use_hyde is None else use_hyde
            if effective_hyde and self.thinking_callback:
                await self.thinking_callback({
                    "type": "thinking",
                    "stage": "hyde",
                    "content": f"正在基于查询「{query}」生成假设性文档...",
                })

            search_query = await self.generate_hypothetical_document(query, use_hyde=use_hyde)

            if effective_hyde and search_query != query and self.thinking_callback:
                await self.thinking_callback({
                    "type": "thinking",
                    "stage": "hyde",
                    "content": "假设性文档生成完成",
                    "details": {
                        "hypothetical_doc_preview": (
                            search_query[:200] + "..." if len(search_query) > 200 else search_query
                        )
                    },
                })

            if self.thinking_callback:
                await self.thinking_callback({
                    "type": "thinking",
                    "stage": "retrieval",
                    "content": "正在执行混合召回与图谱检索...",
                })

            # 1. 知识库召回（RRF 混合 / 纯向量）
            with observability.span(
                "rag.hybrid_retrieve",
                user_id=self.user_id,
                attributes={"use_hybrid": use_hybrid},
            ) as span_meta:
                try:
                    documents = await self.retriever.ainvoke(search_query)
                except Exception as e:
                    self._record_degradation("retrieval", f"混合检索异常（{e}），尝试降级为基础向量检索")
                    fallback_retriever = await self.vector_store.get_retriever(
                        query, self.user_id, use_hybrid=False, top_k=top_k
                    )
                    documents = await fallback_retriever.ainvoke(query)
                span_meta["hit_count"] = len(documents)

            # 2. 用户笔记库召回
            note_docs: list[Document] = []
            if self.note_service is not None and getattr(self.note_service, "notes_store", None) is not None:
                try:
                    note_docs = await asyncio.to_thread(
                        self.note_service.notes_store.similarity_search,
                        search_query,
                        k=3,
                        filter={"user_id": self.user_id},
                    )
                except Exception as e:
                    self._record_degradation("notes", f"笔记向量检索失败（{e}），已降级跳过")

            # 3. NetworkX 用户图谱召回
            graph_docs = await self.retrieve_graph_context(query, use_graph=use_graph)

            for doc in documents:
                doc.metadata["source_type"] = "knowledge_base"
            for doc in note_docs:
                doc.metadata["source_type"] = "note"

            all_documents = note_docs + documents + graph_docs

            logger.info(
                f"【RAG】召回完成: 知识库 {len(documents)} 条, 笔记 {len(note_docs)} 条, "
                f"图谱 {len(graph_docs)} 条, 降级次数 {len(self.last_degradations)}"
            )

            if self.thinking_callback:
                doc_previews = []
                for i, doc in enumerate(all_documents, 1):
                    preview = (
                        doc.page_content[:150] + "..."
                        if len(doc.page_content) > 150
                        else doc.page_content
                    )
                    stype = doc.metadata.get("source_type")
                    if stype == "note":
                        source = f"笔记《{doc.metadata.get('title', '无标题')}》"
                    elif stype == "graph":
                        source = "知识图谱（NetworkX）"
                    else:
                        source = doc.metadata.get("original_filename", doc.metadata.get("source", "unknown"))
                    doc_previews.append({"index": i, "preview": preview, "source": source})
                await self.thinking_callback({
                    "type": "thinking",
                    "stage": "retrieval",
                    "content": (
                        f"检索到 {len(note_docs)} 篇相关笔记, {len(documents)} 篇知识库文档, "
                        f"{len(graph_docs)} 条图谱子图上下文"
                    ),
                    "details": {
                        "documents": doc_previews,
                        "degradations": list(self.last_degradations),
                    },
                })

            return all_documents
        except Exception as e:
            logger.error(f"【RAG】检索文档失败: {e}")
            return []

    @traceable
    async def reorder_documents(
        self,
        query: str,
        documents: list[str],
        *,
        use_rerank: bool | None = None,
        top_k: int | None = None,
    ) -> list[str]:
        """CrossEncoder 精排，异常或超时自动降级回混合召回原序"""
        if not documents:
            return []

        enabled = self.rerank_enabled if use_rerank is None else use_rerank
        if not enabled:
            return documents[:top_k] if top_k is not None else documents

        if self.reorder_service is None:
            self._record_degradation("rerank", "ReorderService 未初始化，降级保持混合召回原序")
            return documents[:top_k] if top_k is not None else documents

        if self.thinking_callback:
            await self.thinking_callback({
                "type": "thinking",
                "stage": "reorder",
                "content": f"正在对 {len(documents)} 个候选文档执行 CrossEncoder 重排序...",
            })

        with observability.span(
            "rag.crossencoder_rerank",
            user_id=self.user_id,
            attributes={"input_count": len(documents)},
        ) as span_meta:
            try:
                result = await self.reorder_service.reorder_documents(
                    query, documents, thinking_callback=self.thinking_callback, top_k=top_k
                )
                span_meta["degraded"] = bool(result.get("degraded", False))
                if result.get("success"):
                    reordered_documents = [doc.get("document", "") for doc in result["documents"]]
                    span_meta["output_count"] = len(reordered_documents)
                    logger.info(f"【RAG】CrossEncoder 重排序成功，返回 {len(reordered_documents)} 个文档")
                    if self.thinking_callback:
                        score_details = [
                            {
                                "rank": i,
                                "score": round(doc.get("similarity", 0), 4),
                                "preview": (
                                    doc.get("document", "")[:100] + "..."
                                    if len(doc.get("document", "")) > 100
                                    else doc.get("document", "")
                                ),
                            }
                            for i, doc in enumerate(result["documents"], 1)
                        ]
                        await self.thinking_callback({
                            "type": "thinking",
                            "stage": "reorder",
                            "content": f"重排序完成，返回 {len(reordered_documents)} 个文档",
                            "details": {"scores": score_details},
                        })
                    return reordered_documents

                reason = result.get("degrade_reason") or result.get("error") or "重排序失败"
                self._record_degradation("rerank", reason)
                return documents[:top_k] if top_k is not None else documents
            except Exception as e:
                span_meta["degraded"] = True
                self._record_degradation("rerank", f"重排序调用异常（{e}），降级保持原序")
                return documents[:top_k] if top_k is not None else documents

    @staticmethod
    def _format_doc(doc: Document) -> str:
        stype = doc.metadata.get("source_type")
        if stype == "note":
            title = doc.metadata.get("title", "无标题")
            return f"[来源：笔记《{title}》]\n{doc.page_content}"
        if stype == "graph":
            return f"[来源：知识图谱]\n{doc.page_content}"
        filename = doc.metadata.get("original_filename", "知识库文档")
        return f"[来源：知识库《{filename}》]\n{doc.page_content}"

    @traceable
    async def get_documents_and_summary(
        self,
        query: str,
        *,
        use_hyde: bool | None = None,
        use_hybrid: bool = True,
        use_rerank: bool | None = None,
        use_graph: bool | None = None,
        top_k: int | None = None,
    ) -> dict:
        """获取检索文档列表与最终摘要（支持按策略开关进行 A/B 对比评测）"""
        if not self.user_id:
            logger.warning("【RAG】user_id 为空，不返回任何文档")
            return {"documents": [], "summary": "抱歉，我没有找到相关的信息。", "degradations": []}

        try:
            documents = await self.retrieve_document(
                query,
                use_hyde=use_hyde,
                use_hybrid=use_hybrid,
                use_graph=use_graph,
                top_k=top_k,
            )
            document_contents = [self._format_doc(doc) for doc in documents]
            reordered_documents = await self.reorder_documents(
                query, document_contents, use_rerank=use_rerank, top_k=top_k
            )

            if not reordered_documents:
                return {
                    "documents": [],
                    "summary": "抱歉，我没有找到相关的信息。",
                    "degradations": list(self.last_degradations),
                }

            if self.chain is None:
                return {
                    "documents": reordered_documents,
                    "summary": reordered_documents[0],
                    "degradations": list(self.last_degradations),
                }

            try:
                max_documents = 3
                if self.thinking_callback:
                    await self.thinking_callback({
                        "type": "thinking",
                        "stage": "summarize",
                        "content": f"正在对前 {min(max_documents, len(reordered_documents))} 个最相关文档进行总结...",
                    })

                async def summarize_document(i: int, doc: str) -> str:
                    single_context = f"【参考资料{i}】:{doc}\n"
                    return await asyncio.wait_for(
                        self.chain.ainvoke({"input": query, "context": single_context}),
                        timeout=30.0,
                    )

                tasks = [
                    summarize_document(i, doc)
                    for i, doc in enumerate(reordered_documents[:max_documents], 1)
                ]
                individual_summaries = await asyncio.gather(*tasks)

                if len(individual_summaries) == 1:
                    return {
                        "documents": reordered_documents,
                        "summary": individual_summaries[0],
                        "degradations": list(self.last_degradations),
                    }

                combined_context = "以下是多个文档的摘要，请综合这些信息生成最终的回答：\n\n"
                for i, summary in enumerate(individual_summaries, 1):
                    combined_context += f"【文档{i}摘要】:{summary}\n\n"

                if self.thinking_callback:
                    await self.thinking_callback({
                        "type": "thinking",
                        "stage": "summarize",
                        "content": "正在综合多个文档生成最终回答...",
                    })

                final_summary = await asyncio.wait_for(
                    self.chain.ainvoke({"input": query, "context": combined_context}),
                    timeout=30.0,
                )
                return {
                    "documents": reordered_documents,
                    "summary": final_summary,
                    "degradations": list(self.last_degradations),
                }
            except TimeoutError:
                logger.error("【RAG】生成摘要超时")
                return {
                    "documents": reordered_documents,
                    "summary": "抱歉，生成摘要超时，请稍后再试。",
                    "degradations": list(self.last_degradations),
                }
        except Exception as e:
            logger.error(f"【RAG】生成摘要失败: {e}", exc_info=True)
            return {
                "documents": [],
                "summary": "抱歉，处理您的请求时出现了错误。",
                "degradations": list(self.last_degradations),
            }

    @traceable
    async def rag_summary(self, query: str) -> str:
        """RAG 摘要"""
        result = await self.get_documents_and_summary(query)
        return result.get("summary", "抱歉，处理您的请求时出现了错误。")
