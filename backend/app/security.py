"""Authentication: bcrypt passwords, JWT in an HttpOnly cookie, CSRF double-submit, rate limit.

Why cookies: a token in localStorage can be read by any injected script; an HttpOnly cookie
cannot. Cookies bring CSRF, so every state-changing request must echo the readable
``csrf_token`` cookie in an ``X-CSRF-Token`` header (double-submit pattern), and cookies are
SameSite=Lax.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta

import bcrypt
import jwt
from bson import ObjectId
from fastapi import Depends, Request, Response

from app.config import Settings, get_settings
from app.db import get_db
from app.errors import AppError, forbidden

SESSION_COOKIE = "aic_session"
CSRF_COOKIE = "aic_csrf"
CSRF_HEADER = "x-csrf-token"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12)).decode()


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), hashed.encode())
    except ValueError:
        return False


def create_token(user: dict, settings: Settings) -> str:
    now = datetime.now(UTC)
    payload = {"sub": str(user["_id"]), "role": user["role"], "iat": now,
               "exp": now + timedelta(minutes=settings.jwt_expires_minutes)}
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


def set_session(response: Response, token: str, settings: Settings) -> str:
    csrf = secrets.token_urlsafe(24)
    max_age = settings.jwt_expires_minutes * 60
    response.set_cookie(SESSION_COOKIE, token, max_age=max_age, httponly=True, secure=settings.cookie_secure,
                        samesite="lax", path="/")
    response.set_cookie(CSRF_COOKIE, csrf, max_age=max_age, httponly=False, secure=settings.cookie_secure,
                        samesite="lax", path="/")
    return csrf


def clear_session(response: Response) -> None:
    response.delete_cookie(SESSION_COOKIE, path="/")
    response.delete_cookie(CSRF_COOKIE, path="/")


def current_user(request: Request, settings: Settings = Depends(get_settings)) -> dict:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        auth = request.headers.get("authorization", "")
        token = auth[7:] if auth.lower().startswith("bearer ") else None
        bearer = True
    else:
        bearer = False
    if not token:
        raise AppError(401, "UNAUTHORIZED", "Please sign in")
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
    except jwt.ExpiredSignatureError as exc:
        raise AppError(401, "SESSION_EXPIRED", "Your session has expired, please sign in again") from exc
    except jwt.InvalidTokenError as exc:
        raise AppError(401, "UNAUTHORIZED", "Invalid session") from exc

    # CSRF applies to cookie sessions only (bearer tokens are not sent automatically by browsers)
    if not bearer and request.method not in SAFE_METHODS:
        header, cookie = request.headers.get(CSRF_HEADER), request.cookies.get(CSRF_COOKIE)
        if not header or not cookie or not secrets.compare_digest(header, cookie):
            raise AppError(403, "CSRF_FAILED", "Missing or invalid CSRF token")

    user = get_db().users.find_one({"_id": ObjectId(payload["sub"]), "active": {"$ne": False}})
    if not user:
        raise AppError(401, "UNAUTHORIZED", "Account not found")
    return user


def require_role(*roles: str):
    def dep(user: dict = Depends(current_user)) -> dict:
        if user["role"] not in roles:
            raise forbidden(f"This action requires the {' or '.join(roles)} role")
        return user

    return dep


class RateLimiter:
    """Sliding-window limiter in process memory (one API instance; use Redis for several)."""

    def __init__(self, limit: int, window_s: int = 300):
        self.limit, self.window = limit, window_s
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                retry = int(self.window - (now - q[0])) + 1
                raise AppError(429, "RATE_LIMITED", f"Too many attempts. Try again in {retry} seconds",
                               {"retry_after": retry})
            q.append(now)

    def reset(self, key: str) -> None:
        with self.lock:
            self.hits.pop(key, None)


def public_user(user: dict) -> dict:
    return {"id": str(user["_id"]), "username": user["username"], "full_name": user["full_name"],
            "role": user["role"], "specialty": user.get("specialty")}
