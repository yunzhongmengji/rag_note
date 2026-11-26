"""
LangGraph 多节点工作流实现：
1. intent_router_node：意图路由（知识问答 / 笔记整理 / 间隔复习 / AI 写作辅助）
2. dual_retrieval_node：双源检索（阶段 2 混合向量召回+重排 + 阶段 1 NetworkX 图谱子图）
3. tool_execution_node：业务工具执行 + 敏感操作拦截（修改/覆盖/删除笔记）
4. human_confirm_node：Human-in-the-loop 人工确认节点（基于 LangGraph interrupt）
5. generate_response_node：整合上下文与结果生成最终回答
"""

import asyncio
import re
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from app.agent.state import AgentGraphState, IntentType
from app.core.logger_handler import logger
from app.core.observability import estimate_token_cost, observability
from app.rag.graph.graph_store import user_graph_store
from app.utils.prompt_loader import load_prompt

_REVIEW_KEYWORDS = ("回顾", "复习", "遗忘曲线", "今日待回顾", "标记已回顾", "测验", "选择题")
_WRITE_KEYWORDS = ("续写", "扩写", "缩写", "润色", "改写", "写作辅助", "帮我写一段")
_SENSITIVE_NOTE_KEYWORDS = ("修改笔记", "覆盖笔记", "更新笔记", "重写笔记", "删除笔记", "替换笔记")
_NOTE_KEYWORDS = ("笔记", "整理笔记", "创建笔记", "笔记统计", "查找笔记", "搜索笔记", "关联笔记")
_UUID_PATTERN = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def classify_intent(query: str) -> tuple[IntentType, str]:
    """低延迟规则意图分类器，降低首字响应延迟（TTFT）"""
    q = (query or "").strip()
    if any(k in q for k in _REVIEW_KEYWORDS):
        return "spaced_review", "命中间隔复习/每日回顾关键词"
    if any(k in q for k in _WRITE_KEYWORDS):
        return "write_assist", "命中 AI 写作辅助（续写/扩写/缩写）关键词"
    if any(k in q for k in _SENSITIVE_NOTE_KEYWORDS) or any(k in q for k in _NOTE_KEYWORDS):
        return "note_organize", "命中笔记整理/修改/统计关键词"
    return "knowledge_qa", "默认路由至知识库与图谱双源问答"


def _extract_write_action(query: str) -> str:
    if "扩写" in query:
        return "expand"
    if "缩写" in query or "精简" in query:
        return "summarize"
    return "continue"


def _extract_note_id(query: str) -> str | None:
    match = _UUID_PATTERN.search(query or "")
    return match.group(0) if match else None


async def intent_router_node(state: AgentGraphState) -> dict[str, Any]:
    """节点 1：意图路由节点"""
    query = state.get("query", "")
    intent, reason = classify_intent(query)
    events = list(state.get("thinking_events") or [])
    events.append(
        {
            "type": "thinking",
            "stage": "intent",
            "content": f"意图识别完成：{intent}（{reason}）",
            "details": {"intent": intent, "reason": reason},
        }
    )
    logger.info(f"【LangGraph·意图路由】user={state.get('user_id')} intent={intent}")
    return {"intent": intent, "intent_reason": reason, "thinking_events": events}


async def dual_retrieval_node(
    state: AgentGraphState,
    *,
    rag_service_factory=None,
    graph_store=None,
) -> dict[str, Any]:
    """
    节点 2：双源检索节点（阶段 2 混合向量召回+CrossEncoder 精排 + 阶段 1 NetworkX 用户图谱）
    严格按 user_id 隔离。
    """
    user_id = state.get("user_id", "")
    query = state.get("query", "")
    events = list(state.get("thinking_events") or [])
    degradations = list(state.get("degradations") or [])

    retrieved_docs: list[str] = []
    sources: list[dict[str, Any]] = []
    graph_triples: list[str] = []

    # 源 1：混合向量检索 + CrossEncoder 重排（内置异常降级）
    try:
        if rag_service_factory is not None:
            rag_service = rag_service_factory(user_id)
        else:
            from app.rag.rag_service import RagService

            rag_service = RagService(user_id=user_id, graph_retrieval_enabled=False)

        raw_docs = await rag_service.retrieve_document(query, use_hybrid=True, use_graph=False)
        formatted_docs = [rag_service._format_doc(doc) for doc in raw_docs]
        reordered = await rag_service.reorder_documents(query, formatted_docs, top_k=5)
        retrieved_docs.extend(reordered)
        degradations.extend(rag_service.last_degradations)

        for idx, doc in enumerate(raw_docs[:5], start=1):
            stype = doc.metadata.get("source_type", "knowledge_base")
            title = (
                doc.metadata.get("title")
                if stype == "note"
                else doc.metadata.get("original_filename", doc.metadata.get("source", "知识库文档"))
            )
            sources.append(
                {
                    "index": idx,
                    "source_type": stype,
                    "title": title,
                    "preview": doc.page_content[:120],
                }
            )
    except Exception as e:
        msg = f"[dual_retrieval.vector] 向量混合检索异常（{e}），已降级跳过"
        degradations.append(msg)
        logger.warning(f"【LangGraph·双源检索】{msg}")

    # 源 2：NetworkX 用户级轻量知识图谱子图检索
    active_graph = graph_store or user_graph_store
    try:
        subgraph = await asyncio.to_thread(active_graph.query_subgraph, user_id, query, 1, 15)
        graph_triples = subgraph.get("triples", [])
        if graph_triples:
            sources.append(
                {
                    "index": len(sources) + 1,
                    "source_type": "graph",
                    "title": "个人知识图谱（NetworkX）",
                    "preview": "；".join(graph_triples[:3]),
                }
            )
    except Exception as e:
        msg = f"[dual_retrieval.graph] 图谱子图检索异常（{e}），已降级跳过"
        degradations.append(msg)
        logger.warning(f"【LangGraph·双源检索】{msg}")

    events.append(
        {
            "type": "thinking",
            "stage": "retrieval",
            "content": f"双源检索完成：命中 {len(retrieved_docs)} 条向量/BM25切片，{len(graph_triples)} 条图谱三元组",
            "details": {"doc_count": len(retrieved_docs), "triple_count": len(graph_triples)},
        }
    )

    return {
        "retrieved_docs": retrieved_docs,
        "graph_triples": graph_triples,
        "sources": sources,
        "degradations": degradations,
        "thinking_events": events,
    }


async def tool_execution_node(state: AgentGraphState) -> dict[str, Any]:
    """
    节点 3：工具调用节点。
    - 对敏感写操作（修改/覆盖/删除笔记）不直接落库，构造 pending_action 并路由至人工确认节点。
    - 对非敏感操作（统计、今日回顾、写作辅助等）直接执行。
    """
    intent = state.get("intent", "knowledge_qa")
    query = state.get("query", "")
    user_id = state.get("user_id", "")
    events = list(state.get("thinking_events") or [])

    # 敏感操作检测：修改/覆盖/删除笔记必须经过 Human-in-the-loop 确认
    if intent == "note_organize" and any(k in query for k in _SENSITIVE_NOTE_KEYWORDS):
        action_type = "delete_note" if "删除笔记" in query else "update_note"
        note_id = _extract_note_id(query) or "latest"
        pending_action = {
            "action": action_type,
            "user_id": user_id,
            "note_id": note_id,
            "instruction": query,
            "preview": f"即将对用户 {user_id} 的笔记（ID: {note_id}）执行 `{action_type}` 操作",
        }
        events.append(
            {
                "type": "thinking",
                "stage": "tool",
                "content": f"检测到敏感笔记变更操作（{action_type}），转入人工确认节点等待用户授权...",
            }
        )
        return {
            "requires_confirmation": True,
            "pending_action": pending_action,
            "thinking_events": events,
        }

    tool_result = ""
    if intent == "spaced_review":
        try:
            from app.db.db_config import AsyncSessionLocal
            from app.services.review_service import review_service

            async with AsyncSessionLocal() as db:
                reviews = await review_service.get_today_reviews(db, user_id)
            if not reviews:
                tool_result = "今日暂无待回顾笔记，继续保持！"
            else:
                lines = [f"今日待回顾笔记共 {len(reviews)} 篇："]
                for i, rv in enumerate(reviews, 1):
                    lines.append(f"{i}. 《{rv['title']}》（第 {rv['review_count'] + 1} 次回顾）")
                tool_result = "\n".join(lines)
        except Exception as e:
            tool_result = f"查询今日回顾列表失败：{e}"

    elif intent == "note_organize":
        try:
            from app.core.background_init import init_manager
            from app.db.db_config import AsyncSessionLocal

            if init_manager.note_service is None:
                tool_result = "笔记服务尚未就绪，请稍后再试。"
            else:
                async with AsyncSessionLocal() as db:
                    if "统计" in query:
                        stats = await init_manager.note_service.get_category_stats(db, user_id)
                        tool_result = f"您当前共有 {stats['total']} 篇笔记，分类统计：{stats['categories']}"
                    else:
                        notes = await init_manager.note_service.search_notes(db, user_id, query, top_k=5)
                        if not notes:
                            tool_result = "未检索到匹配的相关笔记。"
                        else:
                            tool_result = "\n".join(
                                f"{i}. 《{n.title}》: {n.content[:120]}"
                                for i, n in enumerate(notes, 1)
                            )
        except Exception as e:
            tool_result = f"执行笔记整理工具失败：{e}"

    elif intent == "write_assist":
        action = _extract_write_action(query)
        try:
            prompt_tpl = load_prompt("write_assistant_prompt")
            tool_result = prompt_tpl.format(content=query, action=action)
        except Exception:
            tool_result = f"[write_assist:{action}] {query}"

    events.append(
        {
            "type": "thinking",
            "stage": "tool",
            "content": f"工具执行完成（意图: {intent}）",
        }
    )
    return {
        "requires_confirmation": False,
        "pending_action": None,
        "tool_result": tool_result,
        "thinking_events": events,
    }


async def human_confirm_node(
    state: AgentGraphState,
    *,
    note_executor=None,
) -> dict[str, Any]:
    """
    节点 4：人工确认（Human-in-the-loop）节点。
    使用 LangGraph 原生 interrupt() 挂起当前图状态并持久化至 Checkpointer，
    等待前端用户确认后通过 Command(resume={"approved": True/False, ...}) 恢复执行。
    """
    pending_action = state.get("pending_action") or {}
    decision = interrupt(
        {
            "type": "human_confirmation",
            "session_id": state.get("session_id"),
            "user_id": state.get("user_id"),
            "pending_action": pending_action,
            "message": "检测到修改/覆盖/删除笔记等敏感操作，请确认是否继续执行？",
        }
    )

    approved = bool(decision.get("approved", False)) if isinstance(decision, dict) else bool(decision)
    events = list(state.get("thinking_events") or [])

    if not approved:
        reason = (decision.get("feedback") if isinstance(decision, dict) else None) or "用户取消操作"
        events.append(
            {
                "type": "thinking",
                "stage": "confirm",
                "content": f"人工确认拒绝：{reason}，已安全中止敏感写操作",
            }
        )
        return {
            "confirmation_result": {"approved": False, "status": "cancelled", "message": reason},
            "tool_result": f"已根据您的确认取消本次笔记修改操作（原因：{reason}）。",
            "thinking_events": events,
        }

    # 用户确认批准：执行实际敏感笔记变更
    modified_content = decision.get("modified_content") if isinstance(decision, dict) else None
    modified_title = decision.get("modified_title") if isinstance(decision, dict) else None

    if note_executor is not None:
        exec_msg = await note_executor(pending_action, modified_title, modified_content)
    else:
        exec_msg = await _execute_confirmed_note_action(
            pending_action, modified_title, modified_content
        )

    events.append(
        {
            "type": "thinking",
            "stage": "confirm",
            "content": "人工确认通过，已安全执行笔记变更操作",
        }
    )
    return {
        "confirmation_result": {"approved": True, "status": "executed", "message": exec_msg},
        "tool_result": exec_msg,
        "thinking_events": events,
    }


async def _execute_confirmed_note_action(
    pending_action: dict[str, Any],
    modified_title: str | None,
    modified_content: str | None,
) -> str:
    """真正落库执行用户已批准的笔记更新/覆盖/删除操作（严格校验 user_id）"""
    user_id = pending_action.get("user_id", "")
    note_id = pending_action.get("note_id", "")
    action = pending_action.get("action", "update_note")

    try:
        from app.core.background_init import init_manager
        from app.db.db_config import AsyncSessionLocal
        from app.schemas.models import NoteUpdate

        if init_manager.note_service is None:
            return "确认通过，但笔记服务暂未就绪，请稍后重试。"

        async with AsyncSessionLocal() as db:
            if action == "delete_note":
                deleted = await init_manager.note_service.delete_note(db, note_id, user_id)
                return f"已删除笔记 {note_id}。" if deleted else f"未找到属于您的笔记 {note_id}。"

            payload = NoteUpdate(
                title=modified_title,
                content=modified_content or pending_action.get("instruction"),
            )
            updated = await init_manager.note_service.update_note(db, note_id, user_id, payload)
            if updated:
                return f"已按确认更新笔记《{updated.title}》（ID: {updated.id}），并同步刷新向量索引。"
            return f"未找到属于您的笔记 {note_id}，未产生写入。"
    except Exception as e:
        logger.error(f"【LangGraph·人工确认执行】笔记写操作失败: {e}")
        return f"执行已确认的笔记操作失败：{e}"


async def generate_response_node(
    state: AgentGraphState,
    *,
    chat_model=None,
) -> dict[str, Any]:
    """节点 5：综合双源检索结果、工具输出与确认结果生成最终回答"""
    intent = state.get("intent", "knowledge_qa")
    query = state.get("query", "")
    docs = state.get("retrieved_docs") or []
    triples = state.get("graph_triples") or []
    tool_result = state.get("tool_result") or ""
    confirmation_result = state.get("confirmation_result")

    # 人工确认完成后的明确回执直接返回，避免 LLM 幻觉篡改操作结果
    if confirmation_result is not None:
        return {"final_response": tool_result}

    model = chat_model
    if model is None:
        try:
            from app.core.background_init import init_manager

            model = init_manager.chat_model
        except Exception:
            model = None

    if model is not None:
        try:
            with observability.span(
                "langgraph.llm.generate",
                user_id=state.get("user_id"),
                session_id=state.get("session_id"),
                attributes={"intent": intent, "doc_count": len(docs), "triple_count": len(triples)},
            ) as span_meta:
                if intent == "write_assist" and tool_result:
                    resp = await model.ainvoke([HumanMessage(content=tool_result)])
                else:
                    context_parts: list[str] = []
                    if docs:
                        context_parts.append("【混合检索参考资料】\n" + "\n\n".join(docs[:4]))
                    if triples:
                        context_parts.append("【个人知识图谱三元组】\n" + "\n".join(f"- {t}" for t in triples[:10]))
                    if tool_result:
                        context_parts.append("【工具执行结果】\n" + tool_result)

                    context_block = "\n\n".join(context_parts) or "无额外检索资料，请直接结合常识简洁回答。"
                    prompt = load_prompt("agent_answer_prompt").format(
                        query=query, context_block=context_block
                    )
                    resp = await model.ainvoke([HumanMessage(content=prompt)])

                usage = getattr(resp, "usage_metadata", None) or {}
                in_tokens = int(usage.get("input_tokens", 0))
                out_tokens = int(usage.get("output_tokens", 0))
                model_name = getattr(model, "model_name", getattr(model, "model", "unknown"))
                span_meta["model"] = str(model_name)
                span_meta["input_tokens"] = in_tokens
                span_meta["output_tokens"] = out_tokens
                span_meta["estimated_cost_usd"] = estimate_token_cost(str(model_name), in_tokens, out_tokens)
                return {"final_response": str(resp.content)}
        except Exception as e:
            logger.warning(f"【LangGraph·生成节点】LLM 调用失败，回退为结构化摘要输出: {e}")

    # 无 LLM 或异常时的确定性降级回答
    if tool_result:
        return {"final_response": tool_result}
    parts: list[str] = []
    if docs:
        parts.append("基于知识库检索结果：\n" + "\n".join(docs[:2]))
    if triples:
        parts.append("关联知识图谱事实：\n" + "\n".join(f"- {t}" for t in triples[:5]))
    return {"final_response": "\n\n".join(parts) if parts else "抱歉，暂未检索到相关知识内容。"}
