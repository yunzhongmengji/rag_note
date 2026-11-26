"""
用户头像上传路由（收口自原 DjangoUserService /file/upload/，100% 兼容前端 Profile.vue）。
"""

import os
import uuid

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.db_config import get_db
from app.models.user import User
from app.utils.auth_utils import clear_user_cache, get_current_user_id
from app.utils.path_tool import get_data_path

file_router = APIRouter(prefix="/file", tags=["file"])

_ALLOWED_IMG_EXTS = {".jpg", ".jpeg", ".png", ".gif"}
_MAX_IMG_BYTES = 1024 * 1024  # 1MB


@file_router.post("/upload/")
async def upload_avatar(
    img: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
    db: AsyncSession = Depends(get_db),
):
    ext = os.path.splitext(img.filename or "")[1].lower()
    if ext not in _ALLOWED_IMG_EXTS:
        return JSONResponse(status_code=400, content={"img": ["仅支持jpg、jpeg、png、gif格式"]})

    content = await img.read()
    if len(content) > _MAX_IMG_BYTES:
        return JSONResponse(status_code=400, content={"img": ["图片大小不能超过1MB"]})

    media_img_dir = os.path.join(get_data_path(), "media", "img")
    os.makedirs(media_img_dir, exist_ok=True)
    filename = f"{uuid.uuid4().hex[:22]}{ext}"
    filepath = os.path.join(media_img_dir, filename)

    try:
        with open(filepath, "wb") as f:
            f.write(content)
    except Exception:
        return JSONResponse(status_code=200, content={"errno": 1, "message": "图片上传失败"})

    file_url = f"/media/img/{filename}"
    try:
        user = (await db.execute(select(User).where(User.uuid == user_id))).scalar_one_or_none()
        if user:
            user.avatar = file_url
            await db.commit()
            await clear_user_cache(user_id)
    except Exception:
        pass

    return {
        "success": True,
        "data": {
            "url": file_url,
            "alt": "当前加载较为缓慢，请稍后重试",
            "href": file_url,
        },
    }
