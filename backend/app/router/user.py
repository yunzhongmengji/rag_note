"""
统一 FastAPI 用户认证与个人中心路由（完整替代原 DjangoUserService，兼容前端所有接口契约）。
"""

import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.rate_limit import rate_limit
from app.db.db_config import get_db
from app.models.user import User
from app.utils.auth_utils import (
    blacklist_token,
    clear_user_cache,
    create_access_token,
    decode_django_jwt,
    get_current_user_id,
    get_user_info_from_redis,
    hash_password,
    security,
    verify_password,
)

user_router = APIRouter(tags=["user"], prefix="/user")


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=150)
    email: str = Field(..., max_length=254, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    telephone: str | None = None
    password: str = Field(..., min_length=6, max_length=20)
    confirm_password: str = Field(..., min_length=6, max_length=20)


class LoginRequest(BaseModel):
    username: str | None = None
    email: str | None = None
    password: str = Field(..., min_length=6, max_length=20)


class UserUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    username: str | None = None
    telephone: str | None = None
    avatar: str | None = None
    gender: int | None = None
    bio: str | None = None


class ResetPasswordRequest(BaseModel):
    old_password: str = Field(..., min_length=6, max_length=20)
    new_password: str = Field(..., min_length=6, max_length=20)
    confirm_password: str | None = None


class RefreshTokenRequest(BaseModel):
    token: str


def _serialize_user(user: User) -> dict:
    return {
        "uuid": user.uuid,
        "username": user.username,
        "email": user.email,
        "telephone": user.telephone,
        "gender": user.gender,
        "bio": user.bio,
        "avatar": user.avatar,
        "status": user.status,
        "date_joined": user.date_joined.isoformat() if user.date_joined else None,
        "last_login": user.last_login.isoformat() if user.last_login else None,
    }


@user_router.post("/register/")
async def register(
    payload: RegisterRequest,
    db: AsyncSession = Depends(get_db),
    _: None = Depends(rate_limit(limit=5, window=60, scope="user_register")),
):
    if payload.password != payload.confirm_password:
        return JSONResponse(status_code=400, content={"detail": {"confirm_password": ["密码和确认密码不一致"]}})

    telephone = (payload.telephone or "").strip() or None
    if (await db.execute(select(User).where(User.email == payload.email))).scalar_one_or_none():
        return JSONResponse(status_code=400, content={"detail": {"email": ["该邮箱已被注册"]}})
    if telephone and (await db.execute(select(User).where(User.telephone == telephone))).scalar_one_or_none():
        return JSONResponse(status_code=400, content={"detail": {"telephone": ["该电话号码已被注册"]}})

    user = User(
        uuid=uuid.uuid4().hex[:22],
        username=payload.username,
        email=str(payload.email),
        telephone=telephone,
        password=hash_password(payload.password),
        is_active=True,
        status=1,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)

    token, _ = create_access_token(user.uuid, user.username, user.email)
    return JSONResponse(
        status_code=201,
        content={
            "status": 201,
            "message": f"{user.username} 注册成功",
            "user": _serialize_user(user),
            "token": token,
        },
    )


@user_router.post("/login/")
async def login(
    payload: LoginRequest,
    db: AsyncSession = Depends(get_db),
    _: None = Depends(rate_limit(limit=15, window=60, scope="user_login")),
):
    if not payload.username and not payload.email:
        return JSONResponse(status_code=400, content={"detail": {"non_field_errors": ["用户名或邮箱至少提供一个"]}})

    conds = []
    if payload.username:
        conds.append(User.username == payload.username)
    if payload.email:
        conds.append(User.email == payload.email)

    user = (await db.execute(select(User).where(or_(*conds)))).scalars().first()
    if not user:
        return JSONResponse(status_code=400, content={"detail": {"non_field_errors": ["用户名或邮箱不存在"]}})
    if not verify_password(payload.password, user.password):
        return JSONResponse(status_code=400, content={"detail": {"non_field_errors": ["密码错误"]}})
    if user.status != 1:
        return JSONResponse(status_code=400, content={"detail": {"non_field_errors": ["用户状态异常，请检查是否激活或已被锁定"]}})

    user.last_login = datetime.now()
    await db.commit()
    await db.refresh(user)

    token, _ = create_access_token(user.uuid, user.username, user.email)
    return {
        "message": f"{user.username} 登录成功",
        "user": _serialize_user(user),
        "token": token,
    }


@user_router.get("/detail/")
async def get_user_detail(
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db),
):
    user_info = await get_user_info_from_redis(user_id, db=db)
    if not user_info:
        raise HTTPException(status_code=404, detail="用户不存在")
    return {
        "success": True,
        "message": "获取用户详情成功",
        "data": user_info,
    }


@user_router.put("/update/")
async def update_user(
    payload: UserUpdateRequest,
    user_id: str = Depends(get_current_user_id),
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: AsyncSession = Depends(get_db),
):
    user = (await db.execute(select(User).where(User.uuid == user_id))).scalar_one_or_none()
    if not user:
        raise HTTPException(status_code=404, detail="用户不存在")

    telephone = (payload.telephone or "").strip() or None if payload.telephone is not None else user.telephone
    if telephone and telephone != user.telephone:
        conflict = (
            await db.execute(select(User).where(User.telephone == telephone, User.uuid != user_id))
        ).scalar_one_or_none()
        if conflict:
            return JSONResponse(status_code=400, content={"detail": {"telephone": ["该电话号码已被注册"]}})

    if payload.username is not None and payload.username.strip():
        user.username = payload.username.strip()
    if payload.telephone is not None:
        user.telephone = telephone
    if payload.avatar is not None:
        user.avatar = payload.avatar
    if payload.gender is not None:
        user.gender = payload.gender
    if payload.bio is not None:
        user.bio = payload.bio

    await db.commit()
    await db.refresh(user)
    await blacklist_token(credentials.credentials)
    await clear_user_cache(user.uuid)

    new_token, _ = create_access_token(user.uuid, user.username, user.email)
    return {
        "message": "用户信息更新成功",
        "user": _serialize_user(user),
        "token": new_token,
    }


@user_router.post("/reset-password/")
@user_router.post("/change_password/")
async def reset_password(
    payload: ResetPasswordRequest,
    user_id: str = Depends(get_current_user_id),
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: AsyncSession = Depends(get_db),
):
    user = (await db.execute(select(User).where(User.uuid == user_id))).scalar_one_or_none()
    if not user:
        raise HTTPException(status_code=404, detail="用户不存在")
    if not verify_password(payload.old_password, user.password):
        return JSONResponse(status_code=400, content={"detail": {"non_field_errors": ["请检查旧密码是否正确"]}})
    if payload.new_password == payload.old_password:
        return JSONResponse(status_code=400, content={"detail": {"non_field_errors": ["新密码不能和旧密码相同"]}})
    if payload.confirm_password is not None and payload.new_password != payload.confirm_password:
        return JSONResponse(status_code=400, content={"detail": {"non_field_errors": ["新密码和确认密码不一致"]}})

    user.password = hash_password(payload.new_password)
    await db.commit()
    await blacklist_token(credentials.credentials)
    await clear_user_cache(user.uuid)

    new_token, _ = create_access_token(user.uuid, user.username, user.email)
    return {"message": "密码重置成功", "token": new_token}


@user_router.post("/refresh-token/")
async def refresh_token(
    payload: RefreshTokenRequest,
    db: AsyncSession = Depends(get_db),
):
    decoded = decode_django_jwt(payload.token, verify_exp=False)
    if not decoded or not decoded.get("user_id"):
        return JSONResponse(status_code=401, content={"detail": "Token刷新失败"})

    user = (await db.execute(select(User).where(User.uuid == decoded["user_id"]))).scalar_one_or_none()
    if not user:
        return JSONResponse(status_code=401, content={"detail": "Token刷新失败"})

    await blacklist_token(payload.token)
    new_token, expire_time = create_access_token(user.uuid, user.username, user.email)
    return {
        "message": "Token刷新成功",
        "token": new_token,
        "expire_time": expire_time,
    }


@user_router.post("/logout/")
async def logout(authorization: str | None = Header(default=None)):
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        if token:
            await blacklist_token(token)
    return {"message": "用户注销成功"}
