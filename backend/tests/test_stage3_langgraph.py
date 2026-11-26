"""
阶段 3 自动化验证测试：
1. LangGraph 意图路由（知识问答 / 笔记整理 / 间隔复习 / AI 写作辅助）
2. 双源检索（混合向量 + NetworkX 图谱）+ SSE 流式推送（thinking / sources / response / done）
3. Human-in-the-loop（修改笔记触发 interrupt 挂起 -> Checkpointer 持久化 -> 批准/拒绝恢复执行）
4. JWT 签发与解析 + Redis Lua 滑动窗口限流验证
"""

import asyncio
import json
import pathlib
import tempfile
import unittest

from langchain_core.documents import Document
from langgraph.checkpoint.memory import MemorySaver

from app.agent.graph import build_agent_graph, stream_langgraph_agent, stream_langgraph_resume
from app.agent.nodes import classify_intent
from app.core.rate_limit import check_rate_limit_lua
from app.rag.graph.graph_store import UserGraphStore
from app.utils.auth_utils import create_access_token, decode_django_jwt


class _FakeRagService:
    def __init__(self, user_id: str):
        self.user_id = user_id
        self.last_degradations = []

    async def retrieve_document(self, query, **kwargs):
        return [
            Document(
                page_content="LangGraph 支持 Checkpointer 持久化与 interrupt 人工确认。",
                metadata={"source_type": "knowledge_base", "original_filename": "langgraph.md"},
            )
        ]

    @staticmethod
    def _format_doc(doc):
        return f"[来源：知识库《langgraph.md》]\n{doc.page_content}"

    async def reorder_documents(self, query, docs, **kwargs):
        return docs


class _FakeSlidingWindowRedis:
    """模拟 Redis 执行 SLIDING_WINDOW_LUA 语义用于离线单测"""

    def __init__(self):
        self.store: dict[str, list[tuple[int, str]]] = {}

    async def eval(self, script, numkeys, key, now_ms, window_ms, limit, member):
        items = self.store.get(key, [])
        cutoff = int(now_ms) - int(window_ms)
        items = [(ts, m) for ts, m in items if ts > cutoff]
        if len(items) >= int(limit):
            self.store[key] = items
            return [0, len(items)]
        items.append((int(now_ms), str(member)))
        self.store[key] = items
        return [1, len(items)]


def _parse_sse_events(raw_lines: list[str]) -> list[dict]:
    events = []
    for line in raw_lines:
        for part in line.strip().split("\n"):
            if part.startswith("data: "):
                events.append(json.loads(part[6:]))
    return events


class Stage3LangGraphTestCase(unittest.TestCase):
    def test_01_intent_routing(self):
        self.assertEqual(classify_intent("什么是 RRF 混合召回？")[0], "knowledge_qa")
        self.assertEqual(classify_intent("今天有哪些笔记需要回顾？")[0], "spaced_review")
        self.assertEqual(classify_intent("请帮我扩写这段笔记内容")[0], "write_assist")
        self.assertEqual(classify_intent("帮我修改笔记 11111111-1111-1111-1111-111111111111")[0], "note_organize")

    def test_02_dual_retrieval_sse_stream(self):
        async def _run():
            with tempfile.TemporaryDirectory() as tmpdir:
                gstore = UserGraphStore(base_dir=tmpdir)
                gstore.add_document_graph(
                    "user_1",
                    "md5_lg",
                    "langgraph.md",
                    [{"name": "LangGraph", "type": "technology", "description": ""}],
                    [{"source": "LangGraph", "target": "Checkpointer", "relation": "依赖"}],
                )
                graph = build_agent_graph(
                    checkpointer=MemorySaver(),
                    rag_service_factory=lambda uid: _FakeRagService(uid),
                    graph_store=gstore,
                    chat_model=None,
                )
                chunks = []
                async for line in stream_langgraph_agent(
                    "LangGraph 如何实现状态持久化？",
                    session_id="sess_01",
                    user_id="user_1",
                    graph=graph,
                    save_history=False,
                ):
                    chunks.append(line)
                return _parse_sse_events(chunks)

        events = asyncio.run(_run())
        event_types = [e["type"] for e in events]
        self.assertIn("thinking", event_types)
        self.assertIn("sources", event_types)
        self.assertIn("response", event_types)
        self.assertEqual(event_types[-1], "done")

        sources_ev = next(e for e in events if e["type"] == "sources")
        source_types = {s["source_type"] for s in sources_ev["sources"]}
        self.assertIn("knowledge_base", source_types)
        self.assertIn("graph", source_types)

    def test_03_hitl_interrupt_and_resume_approve_and_reject(self):
        executed_calls = []

        async def _fake_note_executor(pending_action, modified_title, modified_content):
            executed_calls.append((pending_action["note_id"], modified_content))
            return f"已成功更新笔记 {pending_action['note_id']}"

        async def _run():
            graph = build_agent_graph(
                checkpointer=MemorySaver(),
                note_executor=_fake_note_executor,
                chat_model=None,
            )

            # 1) 批准分支：触发 interrupt -> resume(approved=True) -> 执行写操作
            first_chunks = []
            async for line in stream_langgraph_agent(
                "请帮我修改笔记 11111111-1111-1111-1111-111111111111 的内容",
                session_id="sess_hitl_ok",
                user_id="user_1",
                graph=graph,
                save_history=False,
            ):
                first_chunks.append(line)
            first_events = _parse_sse_events(first_chunks)
            self.assertTrue(any(e["type"] == "interrupt" for e in first_events))
            self.assertEqual(len(executed_calls), 0)  # 未确认前绝不落库

            resume_ok_chunks = []
            async for line in stream_langgraph_resume(
                session_id="sess_hitl_ok",
                user_id="user_1",
                approved=True,
                modified_content="确认后的新笔记内容",
                graph=graph,
                save_history=False,
            ):
                resume_ok_chunks.append(line)
            resume_ok_events = _parse_sse_events(resume_ok_chunks)
            self.assertEqual(len(executed_calls), 1)
            self.assertEqual(executed_calls[0][1], "确认后的新笔记内容")
            full_text = "".join(e.get("content", "") for e in resume_ok_events if e["type"] == "response")
            self.assertIn("已成功更新笔记", full_text)

            # 2) 拒绝分支：触发 interrupt -> resume(approved=False) -> 不执行写操作
            second_chunks = []
            async for line in stream_langgraph_agent(
                "帮我覆盖笔记 22222222-2222-2222-2222-222222222222",
                session_id="sess_hitl_cancel",
                user_id="user_1",
                graph=graph,
                save_history=False,
            ):
                second_chunks.append(line)
            self.assertTrue(any(e["type"] == "interrupt" for e in _parse_sse_events(second_chunks)))

            resume_no_chunks = []
            async for line in stream_langgraph_resume(
                session_id="sess_hitl_cancel",
                user_id="user_1",
                approved=False,
                feedback="暂不修改",
                graph=graph,
                save_history=False,
            ):
                resume_no_chunks.append(line)
            self.assertEqual(len(executed_calls), 1)  # 拒绝后写操作次数未增加
            cancel_text = "".join(
                e.get("content", "") for e in _parse_sse_events(resume_no_chunks) if e["type"] == "response"
            )
            self.assertIn("取消", cancel_text)

        asyncio.run(_run())

    def test_04_jwt_and_redis_lua_sliding_window(self):
        token, exp = create_access_token("u_123", username="alice", email="alice@example.com")
        payload = decode_django_jwt(token)
        self.assertIsNotNone(payload)
        self.assertEqual(payload["user_id"], "u_123")
        self.assertIn("jti", payload)
        self.assertEqual(payload["exp"], exp)

        async def _check_limit():
            fake_redis = _FakeSlidingWindowRedis()
            r1 = await check_rate_limit_lua(fake_redis, "rate_limit:test:u_123", limit=2, window=60)
            r2 = await check_rate_limit_lua(fake_redis, "rate_limit:test:u_123", limit=2, window=60)
            r3 = await check_rate_limit_lua(fake_redis, "rate_limit:test:u_123", limit=2, window=60)
            return r1, r2, r3

        r1, r2, r3 = asyncio.run(_check_limit())
        self.assertEqual(r1, (True, 1))
        self.assertEqual(r2, (True, 2))
        self.assertEqual(r3, (False, 2))  # 第 3 次触发限流拦截


if __name__ == "__main__":
    unittest.main()
