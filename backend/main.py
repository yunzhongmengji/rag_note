import os
import time
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from starlette.middleware.cors import CORSMiddleware

from app.core.background_init import init_manager
from app.core.failed_response_register import register_exception_handlers
from app.core.logger_handler import logger
from app.core.observability import observability
from app.db.db_config import init_db
from app.db.redis_config import close_redis, connect_redis
from app.router.chat import chat_router
from app.router.file_router import file_router
from app.router.health import health_router
from app.router.knowledge_router import knowledge_router
from app.router.note_router import note_router
from app.router.review_router import review_router
from app.router.user import user_router
from app.services.database_session_manager import init_database_session_manager
from app.utils.path_tool import get_data_path

'''启动 Python 进程
  -> 导入 main.py
  -> load_dotenv 读取环境变量
  -> 创建 FastAPI app
  -> 注册中间件
  -> 挂载各业务 router
  -> 注册异常处理器
  -> uvicorn 启动应用
  -> 触发 startup_event
      -> 初始化 MySQL
      -> 初始化 session_manager
      -> 连接 Redis
      -> 后台加载模型和重排序器
  -> 接收前端请求
  -> 请求经过耗时中间件
  -> 进入对应 router
  -> 返回响应
  -> 应用关闭时触发 shutdown_event
      -> 关闭 Redis'''

# 加载环境变量
load_dotenv()

app = FastAPI()

# 集成限流中间件（暂时注释掉，以免在调试阶段干扰正常请求）
# RateLimitMiddleware 基于令牌桶实现，每 60 秒允许 100 个请求
# 正式部署时可根据接口负载调整限流策略
# 所有限流（包括路由上的 Depends(rate_limit(...))）通过 RATE_LIMIT_ENABLED=false 一键关闭
# app.add_middleware(RateLimitMiddleware, limit=100, window=60)


'''每个 HTTP 请求进来时，先记录开始时间。
继续交给后面的路由处理。
路由处理完返回 response 后，计算耗时。
把耗时写进响应头 X-Process-Time。
最后返回响应。'''
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    trace_id = request.headers.get("X-Trace-Id") or uuid.uuid4().hex[:16]
    start_time = time.time()
    with observability.span(
        "http.request",
        attributes={"trace_id": trace_id, "method": request.method, "path": request.url.path},
    ) as span_meta:
        response = await call_next(request)
        process_time = time.time() - start_time
        span_meta["status_code"] = response.status_code
        response.headers["X-Process-Time"] = str(round(process_time, 4))
        response.headers["X-Trace-Id"] = trace_id
        return response

# 集成API路由
app.include_router(chat_router)
app.include_router(knowledge_router)
app.include_router(health_router)
app.include_router(user_router)
app.include_router(file_router)
app.include_router(note_router)
app.include_router(review_router)

# 挂载用户头像等媒体静态资源目录（替代原 Django /media/）
_media_dir = os.path.join(get_data_path(), "media")
os.makedirs(os.path.join(_media_dir, "img"), exist_ok=True)
app.mount("/media", StaticFiles(directory=_media_dir), name="media")




app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # 允许访问的源
    allow_credentials=True, # 允许携带cookie
    allow_methods=["*"], # 允许的请求方法
    allow_headers=["*"], # 允许的请求头
)

# 注册异常处理函数,作用是让后端异常返回格式更统一，而不是各种报错格式混杂
register_exception_handlers(app)

@app.get("/")
async def root():
    return {"message": "Multimodal RAG Knowledge Engine is running"}


@app.on_event("startup")
async def startup_event():
    """应用启动时初始化可观测性、数据库、会话管理器与后台模型"""
    observability.init(app)

    await init_db()
    logger.info("数据库表结构初始化完成")

    await init_database_session_manager()
    logger.info("数据库会话管理器初始化完成")

    await connect_redis()
    logger.info("Redis连接初始化完成")

    await init_manager.start()
    logger.info("部分资源正在初始化（模型加载、ChromaDB初始化等将在后台继续加载）")


@app.on_event("shutdown")
async def shutdown_event():
    """应用关闭时刷新追踪数据并关闭Redis连接"""
    observability.shutdown()
    await close_redis()
    logger.info("Redis连接已关闭")
