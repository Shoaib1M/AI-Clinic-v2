from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.db import get_db, utcnow
from app.errors import AppError
from app.security import (
    RateLimiter,
    clear_session,
    create_token,
    current_user,
    public_user,
    set_session,
    verify_password,
)
from app.services import audit

router = APIRouter(prefix="/api/auth", tags=["auth"])
_limiter: RateLimiter | None = None


def limiter(settings: Settings = Depends(get_settings)) -> RateLimiter:
    global _limiter
    if _limiter is None:
        _limiter = RateLimiter(settings.login_rate_limit)
    return _limiter


class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


@router.post("/login")
def login(body: LoginIn, request: Request, response: Response, settings: Settings = Depends(get_settings),
          rl: RateLimiter = Depends(limiter)):
    username = body.username.strip().lower()
    key = f"{username}|{request.client.host if request.client else '-'}"
    rl.check(key)
    user = get_db().users.find_one({"username": username, "active": {"$ne": False}})
    if not user or not verify_password(body.password, user["password_hash"]):
        audit.record("auth.login_failed", None, "user", None, username=username)
        raise AppError(401, "INVALID_CREDENTIALS", "Incorrect username or password")
    rl.reset(key)
    token = create_token(user, settings)
    csrf = set_session(response, token, settings)
    get_db().users.update_one({"_id": user["_id"]}, {"$set": {"last_login_at": utcnow()}})
    audit.record("auth.login", user, "user", str(user["_id"]))
    return {"data": {"user": public_user(user), "csrf_token": csrf}}


@router.post("/logout")
def logout(response: Response):
    clear_session(response)
    return {"data": {"ok": True}}


@router.get("/me")
def me(user: dict = Depends(current_user)):
    return {"data": public_user(user)}


@router.get("/demo-accounts")
def demo_accounts(settings: Settings = Depends(get_settings)):
    """Shown on the sign-in page in development, or in production when SHOW_DEMO_ACCOUNTS=true."""
    if settings.app_env == "production" and not settings.show_demo_accounts:
        return {"data": []}
    return {"data": [
        {"username": "dr.mehta", "role": "doctor", "password": settings.demo_doctor_password or None},
        {"username": "frontdesk", "role": "frontdesk", "password": settings.demo_frontdesk_password or None},
    ]}
