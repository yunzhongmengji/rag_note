"""
全局唯一配置单例（基于 pydantic-settings），统一收敛分散的环境变量读取。
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="allow")

    # 运行环境
    ENV: str = "dev"
    DEBUG_MODE: bool = True
    LOG_LEVEL: str = "INFO"

    # 模型与视觉配置
    LLM_TYPE: str = "ALIYUN"
    EMBED_MODEL_TYPE: str = "OLLAMA"
    VISION_ENABLED: bool = True
    RERANKER_MODEL_PATH: str = "./data/models/Qwen3-Reranker-0.6B"

    # ChromaDB 连接模式：local（本地持久化）或 http（独立 ChromaDB 容器）
    CHROMA_MODE: str = "local"
    CHROMA_HOST: str = "localhost"
    CHROMA_PORT: int = 8002

    # MySQL & Redis
    MYSQL_HOST: str = "localhost"
    MYSQL_PORT: int = 3306
    MYSQL_DATABASE: str = "chat_history"
    MYSQL_USER: str = "root"
    MYSQL_PASSWORD: str = ""
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 3

    # Celery
    CELERY_BROKER_URL: str = "redis://localhost:6379/4"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/5"

    # JWT 与限流
    SECRET_KEY: str = "dev_default_secret_key"
    ALGORITHM: str = "HS256"
    RATE_LIMIT_ENABLED: bool = True

    # 混合召回、重排与图谱开关
    HYDE_ENABLED: bool = True
    HYDE_TIMEOUT_SECONDS: float = 8.0
    RRF_K: int = 60
    RERANK_ENABLED: bool = True
    RERANK_TIMEOUT_SECONDS: float = 15.0
    GRAPH_USE_LLM: bool = True
    GRAPH_RETRIEVAL_ENABLED: bool = True
    GRAPH_RETRIEVAL_HOPS: int = 1


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    return AppSettings()


app_settings = get_settings()
