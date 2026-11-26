"""
阶段 4 自动化验证测试：
1. ObservabilityManager 未配置 Langfuse/OTel Key 时平滑降级不阻塞启动
2. observability.span 正常采集耗时、业务属性与异常堆栈
3. estimate_token_cost Token 成本计算正确性
4. docker-compose.yml YAML 结构与核心服务依赖/健康检查/卷持久化完整性校验
"""

import os
import pathlib
import unittest

import yaml

from app.core.observability import ObservabilityManager, estimate_token_cost

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


class Stage4ObservabilityAndDeployTestCase(unittest.TestCase):
    def test_01_observability_graceful_degradation_without_keys(self):
        old_pub = os.environ.pop("LANGFUSE_PUBLIC_KEY", None)
        old_sec = os.environ.pop("LANGFUSE_SECRET_KEY", None)
        old_otel = os.environ.pop("OTEL_ENABLED", None)
        try:
            mgr = ObservabilityManager()
            status = mgr.init()
            self.assertEqual(status, {"langfuse": False, "otel": False})
            self.assertIsNone(mgr.get_langfuse_callback_handler(user_id="u1"))
        finally:
            if old_pub is not None:
                os.environ["LANGFUSE_PUBLIC_KEY"] = old_pub
            if old_sec is not None:
                os.environ["LANGFUSE_SECRET_KEY"] = old_sec
            if old_otel is not None:
                os.environ["OTEL_ENABLED"] = old_otel

    def test_02_span_metrics_and_error_capture(self):
        mgr = ObservabilityManager()
        with mgr.span("rag.test_span", user_id="u1", attributes={"hit_count": 3}) as meta:
            meta["doc_count"] = 3
        self.assertEqual(meta["status"], "ok")
        self.assertIn("latency_ms", meta)
        self.assertEqual(meta["doc_count"], 3)

        captured_meta = {}
        try:
            with mgr.span("rag.error_span", user_id="u1") as err_meta:
                captured_meta = err_meta
                raise ValueError("模拟链路异常")
        except ValueError:
            pass
        self.assertEqual(captured_meta["status"], "error")
        self.assertIn("模拟链路异常", captured_meta["error"])
        self.assertIn("ValueError", captured_meta["traceback"])

    def test_03_token_cost_estimation(self):
        cost = estimate_token_cost("qwen3-max", prompt_tokens=1000, completion_tokens=500)
        self.assertGreater(cost, 0)
        self.assertAlmostEqual(cost, 0.0028 + 0.0056, places=6)

    def test_04_docker_compose_schema_and_services(self):
        compose_path = REPO_ROOT / "docker-compose.yml"
        self.assertTrue(compose_path.exists())
        data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
        services = data.get("services", {})
        for svc in ("mysql", "redis", "chromadb", "backend", "celery-worker", "front"):
            self.assertIn(svc, services)
        self.assertIn("healthcheck", services["mysql"])
        self.assertIn("healthcheck", services["redis"])
        self.assertIn("healthcheck", services["backend"])
        self.assertIn("depends_on", services["backend"])
        self.assertIn("depends_on", services["celery-worker"])
        self.assertTrue({"mysql_data", "redis_data", "chroma_data", "backend_data"} <= set(data.get("volumes", {}).keys()))


if __name__ == "__main__":
    unittest.main()
