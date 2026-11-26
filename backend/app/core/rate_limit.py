"""
基于 Redis Lua 滑动窗口的原子限流器：
- 使用 ZREMRANGEBYSCORE + ZCARD + ZADD + PEXPIRE 保证高并发下的原子性，消除竞态与临界突发
- 支持按接口维度（scope）与用户/IP 维度独立限流
- Redis 不可用时默认平滑放行并记录告警日志，避免限流器自身成为单点故障
"""

import os
import time
import uuid

from fastapi import HTTPException, Request

from app.core.logger_handler import logger
from app.db.redis_config import connect_redis

# 全局开关：通过环境变量 RATE_LIMIT_ENABLED 控制所有限流是否生效
_RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").lower() == "true"

# 原子滑动窗口限流 Lua 脚本
# KEYS[1]: 限流键
# ARGV[1]: 当前毫秒时间戳
# ARGV[2]: 窗口大小（毫秒）
# ARGV[3]: 窗口内最大请求数
# ARGV[4]: 本次请求唯一成员 ID
# 返回值: {是否放行(1/0), 当前窗口请求数}
SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]

redis.call('ZREMRANGEBYSCORE', key, 0, now_ms - window_ms)
local current = redis.call('ZCARD', key)
if current >= limit then
    return {0, current}
end

redis.call('ZADD', key, now_ms, member)
redis.call('PEXPIRE', key, window_ms)
return {1, current + 1}
"""


async def check_rate_limit_lua(
    redis_client,
    key: str,
    limit: int,
    window: int,
) -> tuple[bool, int]:
    """
    执行 Redis Lua 滑动窗口限流检查。
    :return: (allowed, current_count)
    """
    now_ms = int(time.time() * 1000)
    window_ms = int(window * 1000)
    member = f"{now_ms}-{uuid.uuid4().hex[:8]}"
    result = await redis_client.eval(
        SLIDING_WINDOW_LUA,
        1,
        key,
        now_ms,
        window_ms,
        limit,
        member,
    )
    allowed = int(result[0]) == 1
    current_count = int(result[1])
    return allowed, current_count


def _extract_client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
    if forwarded:
        return forwarded
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def rate_limit(limit: int = 10, window: int = 60, scope: str = "aichat"):
    """
    FastAPI 路由级 Redis Lua 滑动窗口限流依赖。
    :param limit: 时间窗口内最大请求数
    :param window: 滑动窗口时长（秒）
    :param scope: 业务限流分组名
    """

    async def dependency(request: Request):
        if not _RATE_LIMIT_ENABLED:
            return

        client_ip = _extract_client_ip(request)
        route_path = request.url.path.strip("/").replace("/", ":") or "root"
        key = f"rate_limit:sliding:{scope}:{route_path}:{client_ip}"

        try:
            redis = await connect_redis()
            allowed, current = await check_rate_limit_lua(redis, key, limit, window)
        except Exception as e:
            logger.warning(f"【限流降级】Redis Lua 限流执行异常（{e}），本次请求平滑放行")
            return

        if not allowed:
            logger.warning(f"【限流拦截】key={key} current={current}/{limit} window={window}s")
            raise HTTPException(
                status_code=429,
                detail="请求过于频繁，请稍后再试",
            )

    return dependency


class RateLimitMiddleware:
    """基于 Redis Lua 滑动窗口的全局限流中间件"""

    def __init__(self, app, limit: int = 100, window: int = 60):
        self.app = app
        self.limit = limit
        self.window = window

    async def __call__(self, scope, receive, send):
        if not _RATE_LIMIT_ENABLED or scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope, receive)
        client_ip = _extract_client_ip(request)
        key = f"rate_limit:sliding:global:{client_ip}"

        try:
            redis = await connect_redis()
            allowed, _ = await check_rate_limit_lua(redis, key, self.limit, self.window)
        except Exception as e:
            logger.warning(f"【全局限流降级】Redis 异常（{e}），平滑放行")
            await self.app(scope, receive, send)
            return

        if not allowed:
            from starlette.responses import JSONResponse

            response = JSONResponse(
                {"code": 429, "message": "请求过于频繁，请稍后再试", "data": None},
                status_code=429,
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)
