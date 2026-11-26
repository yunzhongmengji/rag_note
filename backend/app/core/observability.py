"""
全链路可观测性模块（Langfuse + OpenTelemetry）：
- 统一采集 FastAPI 请求入口、LangGraph 节点流转、混合召回、CrossEncoder 重排与 LLM 调用的耗时、检索命中数、Token 成本与异常堆栈
- 支持通过环境变量开关（LANGFUSE_ENABLED / OTEL_ENABLED），未安装 SDK 或未配置 Key 时自动平滑降级，绝不阻塞服务启动
"""

import contextlib
import os
import time
import traceback
import uuid
from collections.abc import Generator
from typing import Any

from app.core.logger_handler import logger

# 常见模型单价表（USD / 1K tokens，用于本地成本估算与 Langfuse 成本上报）
MODEL_PRICING_PER_1K: dict[str, tuple[float, float]] = {
    "qwen3-max": (0.0028, 0.0112),
    "qwen-max": (0.0028, 0.0112),
    "qwen-plus": (0.0004, 0.0012),
    "qwen-turbo": (0.0001, 0.0003),
    "qwen-vl-max": (0.0030, 0.0090),
    "gpt-4o": (0.0025, 0.0100),
    "gpt-4o-mini": (0.00015, 0.0006),
}


def estimate_token_cost(
    model_name: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> float:
    """估算单次 LLM 调用的美元成本（USD）"""
    key = (model_name or "").lower().strip()
    in_price, out_price = MODEL_PRICING_PER_1K.get(key, (0.001, 0.002))
    cost = (max(0, prompt_tokens) / 1000.0) * in_price + (max(0, completion_tokens) / 1000.0) * out_price
    return round(cost, 6)


class ObservabilityManager:
    """统一管理 Langfuse 与 OpenTelemetry 生命周期及平滑降级"""

    def __init__(self):
        self.enabled = os.getenv("OBSERVABILITY_ENABLED", "true").lower() == "true"
        self.langfuse_enabled = False
        self.otel_enabled = False
        self._langfuse_client = None
        self._otel_tracer = None
        self._initialized = False

    def init(self, fastapi_app=None) -> dict[str, bool]:
        """初始化可观测后端（未配置 Key 或缺少 SDK 时自动降级，不抛异常）"""
        if self._initialized:
            return {"langfuse": self.langfuse_enabled, "otel": self.otel_enabled}
        self._initialized = True

        if not self.enabled:
            logger.info("【可观测】OBSERVABILITY_ENABLED=false，已关闭追踪")
            return {"langfuse": False, "otel": False}

        # 1. 初始化 Langfuse
        lf_switch = os.getenv("LANGFUSE_ENABLED", "auto").lower()
        lf_pub = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        lf_sec = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
        lf_host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com").strip()

        if lf_switch != "false" and lf_pub and lf_sec:
            try:
                from langfuse import Langfuse

                self._langfuse_client = Langfuse(
                    public_key=lf_pub,
                    secret_key=lf_sec,
                    host=lf_host,
                )
                self.langfuse_enabled = True
                logger.info(f"【可观测】Langfuse 已启用: host={lf_host}")
            except Exception as e:
                logger.warning(f"【可观测降级】Langfuse 初始化失败，已降级为本地结构化日志: {e}")
        else:
            logger.info("【可观测】未配置 LANGFUSE_PUBLIC_KEY/SECRET_KEY，Langfuse 平滑降级关闭")

        # 2. 初始化 OpenTelemetry
        otel_switch = os.getenv("OTEL_ENABLED", "false").lower() == "true"
        if otel_switch:
            try:
                from opentelemetry import trace
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
                from opentelemetry.sdk.resources import Resource
                from opentelemetry.sdk.trace import TracerProvider
                from opentelemetry.sdk.trace.export import BatchSpanProcessor

                service_name = os.getenv("OTEL_SERVICE_NAME", "rag-knowledge-engine")
                endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318/v1/traces")
                provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
                provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
                trace.set_tracer_provider(provider)
                self._otel_tracer = trace.get_tracer(service_name)

                if fastapi_app is not None:
                    try:
                        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

                        FastAPIInstrumentor.instrument_app(fastapi_app)
                    except Exception as inst_err:
                        logger.warning(f"【可观测】FastAPI OTel 自动埋点跳过: {inst_err}")

                self.otel_enabled = True
                logger.info(f"【可观测】OpenTelemetry 已启用: endpoint={endpoint}")
            except Exception as e:
                logger.warning(f"【可观测降级】OpenTelemetry 初始化失败，已降级关闭: {e}")

        return {"langfuse": self.langfuse_enabled, "otel": self.otel_enabled}

    def shutdown(self) -> None:
        if self._langfuse_client is not None:
            try:
                self._langfuse_client.flush()
            except Exception as e:
                logger.warning(f"【可观测】Langfuse flush 异常: {e}")

    def get_langfuse_callback_handler(
        self,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        trace_name: str = "langgraph_agent",
    ):
        """返回供 LangChain / LangGraph 使用的 Langfuse CallbackHandler；未启用时返回 None"""
        if not self.langfuse_enabled:
            return None
        try:
            from langfuse.callback import CallbackHandler

            return CallbackHandler(
                public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
                secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
                host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
                user_id=user_id,
                session_id=session_id,
                trace_name=trace_name,
            )
        except Exception as e:
            logger.warning(f"【可观测降级】创建 Langfuse CallbackHandler 失败: {e}")
            return None

    @contextlib.contextmanager
    def span(
        self,
        name: str,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        """
        轻量通用追踪 Span 上下文管理器：
        自动采集耗时（latency_ms）、自定义业务指标（命中数、Token 成本等）与异常堆栈，
        并同步上报至 OpenTelemetry / Langfuse（若启用）及结构化日志。
        """
        meta: dict[str, Any] = dict(attributes or {})
        meta.setdefault("trace_id", uuid.uuid4().hex[:16])
        if user_id:
            meta["user_id"] = user_id
        if session_id:
            meta["session_id"] = session_id

        start = time.perf_counter()
        otel_ctx = (
            self._otel_tracer.start_as_current_span(name)
            if self.otel_enabled and self._otel_tracer is not None
            else contextlib.nullcontext()
        )
        lf_span = None
        if self.langfuse_enabled and self._langfuse_client is not None:
            try:
                lf_trace = self._langfuse_client.trace(
                    name=name,
                    user_id=user_id,
                    session_id=session_id,
                    metadata=meta,
                )
                lf_span = lf_trace.span(name=name, metadata=meta)
            except Exception:
                lf_span = None

        with otel_ctx as otel_span:
            try:
                yield meta
                elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
                meta["latency_ms"] = elapsed_ms
                meta["status"] = "ok"

                if otel_span is not None:
                    for k, v in meta.items():
                        if isinstance(v, (str, int, float, bool)):
                            otel_span.set_attribute(k, v)
                if lf_span is not None:
                    try:
                        lf_span.end(metadata=meta)
                    except Exception:
                        pass

                logger.info(f"【Trace】span={name} latency_ms={elapsed_ms} meta={meta}")
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
                meta["latency_ms"] = elapsed_ms
                meta["status"] = "error"
                meta["error"] = str(exc)
                meta["traceback"] = traceback.format_exc(limit=5)

                if otel_span is not None:
                    otel_span.record_exception(exc)
                if lf_span is not None:
                    try:
                        lf_span.end(level="ERROR", status_message=str(exc), metadata=meta)
                    except Exception:
                        pass

                logger.error(f"【Trace·ERROR】span={name} latency_ms={elapsed_ms} error={exc}")
                raise


observability = ObservabilityManager()
