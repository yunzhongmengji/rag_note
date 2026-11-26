"""
LangGraph StateGraph 编译、Checkpointer 持久化与 SSE 流式驱动层。
"""

import asyncio
import functools
import json
from collections.abc import AsyncGenerator
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.agent.nodes import (
    dual_retrieval_node,
    generate_response_node,
    human_confirm_node,
    intent_router_node,
    tool_execution_node,
)
from app.agent.state import AgentGraphState
from app.core.logger_handler import logger
from app.core.observability import observability


def _route_after_intent(state: AgentGraphState) -> str:
    if state.get("intent") == "knowledge_qa":
        return "dual_retrieval"
    return "tool_execution"


def _route_after_tool(state: AgentGraphState) -> str:
    if state.get("requires_confirmation"):
        return "human_confirm"
    return "generate_response"


def build_agent_graph(
    checkpointer=None,
    *,
    rag_service_factory=None,
    graph_store=None,
    chat_model=None,
    note_executor=None,
):
    """构建并编译带有 Checkpointer 与 Human-in-the-loop 中断能力的 LangGraph 工作流"""
    builder = StateGraph(AgentGraphState)

    builder.add_node("intent_router", intent_router_node)
    builder.add_node(
        "dual_retrieval",
        functools.partial(
            dual_retrieval_node,
            rag_service_factory=rag_service_factory,
            graph_store=graph_store,
        ),
    )
    builder.add_node("tool_execution", tool_execution_node)
    builder.add_node(
        "human_confirm",
        functools.partial(human_confirm_node, note_executor=note_executor),
    )
    builder.add_node(
        "generate_response",
        functools.partial(generate_response_node, chat_model=chat_model),
    )

    builder.add_edge(START, "intent_router")
    builder.add_conditional_edges(
        "intent_router",
        _route_after_intent,
        {
            "dual_retrieval": "dual_retrieval",
            "tool_execution": "tool_execution",
        },
    )
    builder.add_edge("dual_retrieval", "generate_response")
    builder.add_conditional_edges(
        "tool_execution",
        _route_after_tool,
        {
            "human_confirm": "human_confirm",
            "generate_response": "generate_response",
        },
    )
    builder.add_edge("human_confirm", "generate_response")
    builder.add_edge("generate_response", END)

    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=active_checkpointer)


# 全局单例 Checkpointer 与编译后的图（按 thread_id = "{user_id}:{session_id}" 严格隔离）
_default_checkpointer = MemorySaver()
_default_agent_graph = build_agent_graph(checkpointer=_default_checkpointer)


def get_agent_graph():
    return _default_agent_graph


def get_thread_config(user_id: str, session_id: str) -> dict[str, Any]:
    config: dict[str, Any] = {"configurable": {"thread_id": f"{user_id}:{session_id}"}}
    lf_handler = observability.get_langfuse_callback_handler(
        user_id=user_id,
        session_id=session_id,
        trace_name="langgraph_agent_workflow",
    )
    if lf_handler is not None:
        config["callbacks"] = [lf_handler]
    return config


def _sse_line(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def stream_langgraph_agent(
    query: str,
    session_id: str,
    user_id: str,
    *,
    graph=None,
    save_history: bool = True,
) -> AsyncGenerator[str, None]:
    """
    执行 LangGraph 工作流并通过 SSE 实时推送：
    - response 握手（携带 session_id）
    - thinking（意图、双源检索、工具、确认状态）
    - sources（向量/笔记/图谱检索来源）
    - interrupt（敏感操作挂起，等待前端用户确认）
    - response（逐块流式文本）
    - done
    """
    active_graph = graph or get_agent_graph()
    config = get_thread_config(user_id, session_id)
    emitted_thinking = 0
    final_response = ""
    interrupted_payload = None

    yield _sse_line({"type": "response", "content": "", "session_id": session_id})

    try:
        history: list[tuple[str, str]] = []
        if save_history:
            try:
                from app.services import session_manager as sm

                if sm.session_manager is not None:
                    history = await sm.session_manager.get_history(session_id, user_id)
            except Exception as e:
                logger.warning(f"【LangGraph·SSE】读取历史会话失败（继续无历史执行）: {e}")

        initial_state: AgentGraphState = {
            "user_id": user_id,
            "session_id": session_id,
            "query": query,
            "chat_history": history,
            "thinking_events": [],
            "degradations": [],
        }

        async for update in active_graph.astream(initial_state, config=config, stream_mode="updates"):
            if "__interrupt__" in update:
                raw_interrupts = update["__interrupt__"]
                if raw_interrupts:
                    first = raw_interrupts[0]
                    interrupted_payload = getattr(first, "value", first)
                continue

            for _node_name, node_output in update.items():
                if not isinstance(node_output, dict):
                    continue
                events = node_output.get("thinking_events") or []
                for ev in events[emitted_thinking:]:
                    yield _sse_line(ev)
                emitted_thinking = len(events)

                if node_output.get("sources"):
                    yield _sse_line(
                        {
                            "type": "sources",
                            "session_id": session_id,
                            "sources": node_output["sources"],
                        }
                    )

                if node_output.get("final_response"):
                    final_response = node_output["final_response"]

        if interrupted_payload is not None:
            yield _sse_line(
                {
                    "type": "interrupt",
                    "session_id": session_id,
                    "thread_id": config["configurable"]["thread_id"],
                    "payload": interrupted_payload,
                }
            )
            yield _sse_line({"type": "done", "session_id": session_id, "interrupted": True})
            return

        if save_history and final_response:
            try:
                from app.services import session_manager as sm

                if sm.session_manager is not None:
                    await sm.session_manager.add_message(session_id, user_id, query, final_response)
            except Exception as e:
                logger.warning(f"【LangGraph·SSE】保存会话历史失败: {e}")

        # 流式分块推送回答文本（降低 TTFT 感知延迟）
        chunk_size = 8
        for idx in range(0, len(final_response), chunk_size):
            yield _sse_line({"type": "response", "content": final_response[idx : idx + chunk_size]})
            await asyncio.sleep(0.01)

        yield _sse_line({"type": "done", "session_id": session_id, "interrupted": False})
    except Exception as e:
        logger.error(f"【LangGraph·SSE】执行失败: {e}", exc_info=True)
        yield _sse_line({"type": "error", "content": f"错误: {e}", "session_id": session_id})
        yield _sse_line({"type": "done", "session_id": session_id})


async def stream_langgraph_resume(
    session_id: str,
    user_id: str,
    *,
    approved: bool,
    feedback: str | None = None,
    modified_title: str | None = None,
    modified_content: str | None = None,
    graph=None,
    save_history: bool = True,
) -> AsyncGenerator[str, None]:
    """恢复被 human_confirm_node 中断的 LangGraph 工作流，并 SSE 流式推送执行结果"""
    active_graph = graph or get_agent_graph()
    config = get_thread_config(user_id, session_id)
    resume_value = {
        "approved": approved,
        "feedback": feedback,
        "modified_title": modified_title,
        "modified_content": modified_content,
    }
    final_response = ""

    yield _sse_line({"type": "response", "content": "", "session_id": session_id})

    try:
        async for update in active_graph.astream(
            Command(resume=resume_value), config=config, stream_mode="updates"
        ):
            for _node_name, node_output in update.items():
                if not isinstance(node_output, dict):
                    continue
                for ev in node_output.get("thinking_events") or []:
                    if ev.get("stage") == "confirm":
                        yield _sse_line(ev)
                if node_output.get("final_response"):
                    final_response = node_output["final_response"]

        if save_history and final_response:
            try:
                from app.services import session_manager as sm

                if sm.session_manager is not None:
                    action_label = "[人工确认：批准]" if approved else "[人工确认：取消]"
                    await sm.session_manager.add_message(session_id, user_id, action_label, final_response)
            except Exception as e:
                logger.warning(f"【LangGraph·恢复】保存会话历史失败: {e}")

        chunk_size = 8
        for idx in range(0, len(final_response), chunk_size):
            yield _sse_line({"type": "response", "content": final_response[idx : idx + chunk_size]})
            await asyncio.sleep(0.01)

        yield _sse_line({"type": "done", "session_id": session_id, "resumed": True})
    except Exception as e:
        logger.error(f"【LangGraph·恢复】执行失败: {e}", exc_info=True)
        yield _sse_line({"type": "error", "content": f"恢复执行失败: {e}", "session_id": session_id})
        yield _sse_line({"type": "done", "session_id": session_id})
