"""Settings from environment variables and the repository-root ``.env`` file."""

from __future__ import annotations

import secrets
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore", env_file_encoding="utf-8")

    app_env: str = "development"  # development | production | testing

    mongodb_uri: str = "mongomock://"
    mongodb_db: str = "ai_clinic_v2"
    mongodb_timeout_ms: int = 5000

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_fallback_models: str = "gemini-3.5-flash-lite"
    gemini_timeout_s: float = 20.0

    jwt_secret: str = Field(default_factory=lambda: secrets.token_urlsafe(48))
    jwt_expires_minutes: int = 480
    cookie_secure: bool = False

    cors_origins: str = "http://localhost:5173"
    public_app_url: str = "http://localhost:5173"

    clinic_name: str = "AI Clinic v2 Demo"
    clinic_address: str = "Research demo, not for clinical use"
    clinic_tz: str = "Asia/Kolkata"

    artifacts_dir: Path = BACKEND / "artifacts"
    demo_doctor_password: str = ""
    demo_frontdesk_password: str = ""
    log_level: str = "INFO"

    # agent policy (see docs/EVALUATION.md for how these were chosen)
    agent_confidence: float = 0.85
    agent_max_questions: int = 20
    agent_refer_below: float = 0.5

    login_rate_limit: int = 10  # attempts per 5 minutes per username + IP

    # hosting: serve the built React app from this API (one service, same-origin cookies)
    static_dir: Path | None = None
    # list the demo logins on the sign-in page even in production (public demo deployments)
    show_demo_accounts: bool = False

    @field_validator("app_env")
    @classmethod
    def _env(cls, v: str) -> str:
        if v not in {"development", "production", "testing"}:
            raise ValueError("APP_ENV must be development, production or testing")
        return v

    @model_validator(mode="after")
    def _production_checks(self) -> Settings:
        if self.app_env == "production":
            if len(self.jwt_secret) < 32:
                raise ValueError("JWT_SECRET must be at least 32 characters in production")
            if self.mongodb_uri.startswith("mongomock"):
                raise ValueError("MONGODB_URI must point at a real MongoDB server in production")
        return self

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def app_url(self) -> str:
        """Public URL used in intake links. Render sets RENDER_EXTERNAL_URL automatically."""
        import os

        return (os.environ.get("RENDER_EXTERNAL_URL") if self.public_app_url == "http://localhost:5173" else None) \
            or self.public_app_url

    @property
    def llm_enabled(self) -> bool:
        return bool(self.gemini_api_key) and self.app_env != "testing"


@lru_cache
def get_settings() -> Settings:
    return Settings()
