# FastAPI 后端与 Celery Worker 共用生产镜像
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 安装 libmagic（python-magic 依赖）、curl（健康检查）与常见文档解析底层库
RUN apt-get update && apt-get install -y --no-install-recommends \
    libmagic1 \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 安装 uv 包管理器
RUN pip install --no-cache-dir uv

# 先复制依赖清单利用构建缓存
COPY pyproject.toml ./
RUN uv pip install --system .

# 复制业务源码
COPY . .

RUN mkdir -p /app/data/chromadb /app/data/knowledge_graph /app/data/uploads /app/data/extracted_images /app/logs

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
