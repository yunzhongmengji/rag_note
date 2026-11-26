"""
Celery 异步任务应用配置（Redis Broker + Result Backend）。
用于解耦耗时的多模态文档解析、向量化入库与 GraphRAG 图谱构建。
"""

import os

from dotenv import load_dotenv

load_dotenv()

CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/4")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/5")

try:
    from celery import Celery

    celery_app = Celery(
        "rag_knowledge_engine",
        broker=CELERY_BROKER_URL,
        backend=CELERY_RESULT_BACKEND,
        include=["app.tasks.document_tasks"],
    )

    celery_app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        timezone="Asia/Shanghai",
        enable_utc=False,
        task_track_started=True,
        task_acks_late=True,
        worker_prefetch_multiplier=1,
        result_expires=3600,
        task_default_queue="document_ingestion",
        task_routes={
            "app.tasks.document_tasks.*": {"queue": "document_ingestion"},
        },
    )
except ImportError:
    celery_app = None
