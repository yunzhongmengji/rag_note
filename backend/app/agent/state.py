"""
LangGraph Agent 工作流状态定义。
"""

from typing import Any, Literal, TypedDict

IntentType = Literal["knowledge_qa", "note_organize", "spaced_review", "write_assist"]


class AgentGraphState(TypedDict, total=False):
    # 基础上下文（严格按 user_id 隔离）
    user_id: str
    session_id: str
    query: str
    chat_history: list[tuple[str, str]]

    # 意图路由结果
    intent: IntentType
    intent_reason: str

    # 双源检索结果（混合向量 + NetworkX 图谱）
    retrieved_docs: list[str]
    graph_triples: list[str]
    sources: list[dict[str, Any]]
    degradations: list[str]

    # 工具执行与人工确认（HITL）
    tool_result: str
    requires_confirmation: bool
    pending_action: dict[str, Any] | None
    confirmation_result: dict[str, Any] | None

    # 思考过程与最终输出
    thinking_events: list[dict[str, Any]]
    final_response: str
