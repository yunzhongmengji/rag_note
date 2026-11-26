# 多模态 RAG 智能笔记与知识引擎

生产级 **多模态 RAG 智能笔记与知识引擎**，基于 **FastAPI + LangGraph + ChromaDB + NetworkX + CrossEncoder + Celery + Redis + MySQL + Docker Compose + Langfuse/OpenTelemetry + Ragas + Vue 3** 构建，全面实现用户级数据隔离（`user_id`）、异步解耦入库、双源检索与人工确认（Human-in-the-loop）工作流。

---

## 一、系统架构图

```mermaid
flowchart LR
    U["Vue 3 前端 / API 调用方"] -->|JWT + SSE| API["FastAPI 网关 (:8000)<br/>JWT鉴权 / Redis Lua限流 / OTel埋点"]

    subgraph Ingestion["异步文档入库与 GraphRAG"]
        API -->|POST /knowledge/add/async<br/>MD5 联合唯一去重| MQ["Redis Broker"]
        MQ --> CW["Celery Worker<br/>PDF视觉/Word/PPTX 解析"]
        CW -->|写入切片| CH["ChromaDB<br/>(user_id 隔离)"]
        CW -->|实体关系抽取| NX["NetworkX 用户图谱<br/>JSON / GraphML"]
        CW -->|状态更新/失败回滚| DB["MySQL 8.0"]
    end

    subgraph AgentFlow["LangGraph 状态图与混合检索"]
        API -->|POST /chat/agent/query/stream| LG["LangGraph StateGraph<br/>意图路由 -> 双源检索 / 工具调用"]
        LG -->|HyDE + BM25 + ChromaDB RRF| CH
        LG -->|k-hop 子图查询| NX
        LG -->|CrossEncoder 精排 + 异常降级| RR["ReorderService"]
        LG -->|敏感笔记修改 interrupt| HITL["Checkpointer 挂起<br/>等待 /chat/agent/confirm/stream"]
    end

    API -.->|全链路追踪 & Token 成本| OBS["Langfuse / OpenTelemetry"]
    CH -.-> EVAL["Ragas 自动化评测<br/>backend/eval/run_ragas_eval.py"]
```

---

## 二、核心工程特性

1. **多模态解析、Celery 异步入库与轻量 GraphRAG**
   - 支持 **PDF（PyMuPDF + pHash 去重 + 可配置 VLM 视觉理解）**、**Word（`python-docx` 段落+表格）**、**PPTX（`python-pptx` 幻灯片+备注）**、Markdown 与 TXT。
   - MySQL `document_md5_records` 表基于 `(user_id, md5)` 联合唯一索引防重；Celery 异步解析入库失败时自动清理 ChromaDB 切片、回滚 NetworkX 图谱节点/边并标记 `rolled_back`，保障多库一致。
   - 基于 **NetworkX (`DiGraph`)** 构建按 `user_id` 隔离的轻量知识图谱，持久化为 `graph.json` 与 `graph.graphml`。
2. **HyDE + RRF 混合召回、CrossEncoder 重排与异常降级**
   - 中英文双语分词 `BM25` + `ChromaDB` 向量召回，采用 **RRF（倒数排名融合，`k=60`）** 融合候选切片。
   - `CrossEncoder` 精排与 `HyDE` 均支持环境变量开关和超时控制；任何环节超时或异常自动平滑降级并记录降级日志。
3. **LangGraph 状态图、Human-in-the-loop 与高可用交互**
   - 包含意图路由（知识问答 / 笔记整理 / 间隔复习 / AI 写作辅助）、双源检索、工具调用与 `interrupt` 人工确认节点，修改/覆盖/删除笔记前挂起等待前端确认后恢复执行。
   - 全接口严格校验 JWT `user_id`，基于 **Redis Lua 滑动窗口脚本**实现原子接口限流，问答与写作统一采用 FastAPI SSE 流式推送。
4. **生产编排与全链路可观测**
   - 内置 `Langfuse` + `OpenTelemetry` 埋点，采集各环节耗时、检索命中数、Token 成本与异常堆栈（未配置 Key 自动平滑降级不阻塞启动）。
   - 根目录 `docker-compose.yml` 一键编排 MySQL、Redis、ChromaDB、FastAPI、Celery Worker 与可选 Vue 3 前端。

---

## 三、快速启动（Docker Compose 一键编排）

```bash
# 1. 复制环境变量模板并填写 API Key（如 ALIYUN_ACCESS_KEY_SECRET、SECRET_KEY）
cp .env.example .env

# 2. 启动后端全套生产服务（MySQL + Redis + ChromaDB + FastAPI + Celery Worker）
docker compose up -d --build

# 3. 如需同时构建并启动 Vue 3 前端（端口 3000）
docker compose --profile full up -d --build

# 4. 检查服务健康状态
docker compose ps
curl http://127.0.0.1:8000/health/ready
```

---

## 四、本地开发与 Celery Worker 启动

```bash
cd backend
uv sync

# 启动 FastAPI 后端（端口 8000）
uv run uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# 另开终端启动 Celery Worker（处理异步文档解析与 GraphRAG 构建）
uv run celery -A app.tasks.celery_app:celery_app worker -Q document_ingestion -l info --concurrency=2
```

---

## 五、Ragas 自动化评测与单元测试

```bash
cd backend

# 运行全套单元测试（阶段 1 ~ 阶段 4）
.venv/bin/python -m unittest discover -s tests -p "test_stage*.py" -v

# 运行 Ragas 对比评测（离线代理模式，立即可复现并生成 Markdown 报告）
.venv/bin/python eval/run_ragas_eval.py --mode offline

# 运行在线完整 Ragas 评测（需配置 .env 中 LLM / Embedding 密钥并安装 ragas）
uv run python eval/run_ragas_eval.py --mode ragas
```

评测报告默认输出至 `backend/eval/reports/ragas_comparison_report.md`。
