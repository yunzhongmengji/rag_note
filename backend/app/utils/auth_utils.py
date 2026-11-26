"""
统一 FastAPI JWT 认证与密码哈希工具：
- 兼容 Django PBKDF2-SHA256 存量密码格式（pbkdf2_sha256$<iterations>$<salt>$<b64hash>）
- 统一 HS256 JWT 签发、解析、Redis 黑名单撤销与 user_id 强校验
"""

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt

from app.core.failed_response import logger
from app.db.redis_config import connect_redis, set_redis_cache

load_dotenv()

SECRET_KEY = os.getenv("SECRET_KEY") or os.getenv("JWT_SECRET_KEY") or "dev_default_secret_key"
ALGORITHM = os.getenv("ALGORITHM", "HS256")
TOKEN_EXPIRE_SECONDS = int(os.getenv("JWT_EXPIRE_SECONDS", "86400"))

security = HTTPBearer()


def hash_password(password: str, iterations: int = 260000) -> str:
    """生成兼容 Django PBKDF2-SHA256 格式的密码哈希"""
    salt = secrets.token_urlsafe(12)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations)
    b64_hash = base64.b64encode(dk).decode("ascii")
    return f"pbkdf2_sha256${iterations}${salt}${b64_hash}"


def verify_password(password: str, encoded: str) -> bool:
    """校验 PBKDF2-SHA256 密码哈希（兼容 Django 存量密码）"""
    try:
        algorithm, iter_str, salt, stored_hash = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt.encode("utf-8"), int(iter_str)
        )
        computed = base64.b64encode(dk).decode("ascii")
        return hmac.compare_digest(computed, stored_hash)
    except Exception:
        return False


def create_access_token(
    user_id: str,
    username: str = "",
    email: str = "",
    expires_seconds: int = TOKEN_EXPIRE_SECONDS,
) -> tuple[str, int]:
    """签发符合全局契约（含 user_id, jti, iat, exp）的 HS256 JWT Token"""
    now = int(time.time())
    exp = now + expires_seconds
    payload = {
        "user_id": user_id,
        "username": username,
        "email": email,
        "iat": now,
        "exp": exp,
        "jti": str(uuid.uuid4()),
    }
    token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    return token, exp


def decode_django_jwt(token: str, verify_exp: bool = True) -> dict[str, Any] | None:
    """解析 JWT Token（保留函数名兼容全仓引用）"""
    try:
        return jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM],
            options={"verify_exp": verify_exp},
        )
    except JWTError:
        return None


async def blacklist_token(token: str) -> None:
    """将 JWT 加入 Redis 黑名单（TTL 为剩余有效期）"""
    payload = decode_django_jwt(token, verify_exp=False)
    if not payload or not payload.get("jti"):
        return
    jti = payload["jti"]
    exp = int(payload.get("exp", 0))
    ttl = max(60, exp - int(time.time())) if exp > int(time.time()) else TOKEN_EXPIRE_SECONDS
    try:
        redis_client = await connect_redis()
        await redis_client.setex(f":1:blacklist:{jti}", ttl, "1")
    except Exception as e:
        logger.warning(f"【JWT黑名单】写入 Redis 失败: {e}")


async def clear_user_cache(user_id: str) -> None:
    """清除 Redis 用户详情缓存"""
    try:
        redis_client = await connect_redis()
        await redis_client.delete(f":1:user:{user_id}")
    except Exception as e:
        logger.warning(f"【用户缓存】清除 Redis 失败: {e}")


async def get_current_user_id(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    """从 Bearer JWT 中提取并验证当前用户 user_id"""
    token = credentials.credentials
    payload = decode_django_jwt(token)

    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    jti = payload.get("jti")
    if jti:
        try:
            redis_client = await connect_redis()
            if await redis_client.exists(f":1:blacklist:{jti}") or await redis_client.exists(f"blacklist:{jti}"):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Token has been revoked",
                    headers={"WWW-Authenticate": "Bearer"},
                )
        except HTTPException:
            raise
        except Exception as e:
            logger.warning(f"【JWT校验】Redis 黑名单检查异常（平滑降级放行）: {e}")

    user_id: str | None = payload.get("user_id")
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not find user ID in token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user_id


async def get_user_info_from_redis(user_id: str, db=None) -> dict[str, Any] | None:
    """优先从 Redis 读取用户信息，未命中时回源 MySQL user_service 表并回填缓存"""
    key = f":1:user:{user_id}"
    try:
        redis_client = await connect_redis()
        cached = await redis_client.get(key)
        if cached:
            return json.loads(cached)
    except Exception as e:
        logger.warning(f"【用户缓存】读取 Redis 失败: {e}")

    if db is None:
        return None

    from sqlalchemy import select

    from app.models.user import User

    result = await db.execute(select(User).where(User.uuid == user_id))
    user = result.scalar_one_or_none()
    if not user:
        return None

    user_info = {
        "id": user.uuid,
        "username": user.username,
        "email": user.email,
        "avatar": user.avatar,
        "telephone": user.telephone,
        "gender": user.gender,
        "bio": user.bio,
        "create_time": user.date_joined.isoformat() if user.date_joined else None,
        "last_login": user.last_login.isoformat() if user.last_login else None,
    }
    await set_redis_cache(key, user_info, expire=3600)
    return user_info
