"""FastAPI application factory.

    uvicorn app.main:app --reload            (from backend/)
    open http://127.0.0.1:8000/docs          (interactive OpenAPI docs)
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app import db as database
from app import errors
from app.config import Settings, get_settings
from app.routers import appointments, auth, insights, intake, patients, prescriptions

log = logging.getLogger("app")


def create_app(settings: Settings | None = None, connect_db: bool = True) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if connect_db:
            d = database.connect(settings)
            try:
                database.init_db(d)
                # in-memory demo database: fill it so the app is usable immediately
                if settings.mongodb_uri.startswith("mongomock") and settings.app_env == "development" \
                        and d.users.count_documents({}) == 0:
                    from app.cli import seed

                    seed(reset=False, use_connected=True)
                elif settings.show_demo_accounts:  # hosted demo: keep demo logins in step with env vars
                    from app.cli import sync_demo_passwords

                    changed = sync_demo_passwords(d, settings)
                    if changed:
                        log.info("demo passwords synced for %s", ", ".join(changed))
            except Exception:  # noqa: BLE001 - app still starts; /api/health reports the problem
                log.exception("database initialisation failed")
        from app.ml.runtime import runtime_available

        runtime_available()  # load the model at startup rather than on the first request
        yield

    app = FastAPI(title="AI Clinic v2 API", version="2.0.0", lifespan=lifespan,
                  description="Clinic workflow with an adaptive DDXPlus intake agent and a Gemini copilot. "
                              "Research demo, not a medical device.")
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_list, allow_credentials=True,
                       allow_methods=["*"], allow_headers=["*"])
    errors.install(app)

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        response.headers["x-content-type-options"] = "nosniff"
        response.headers["referrer-policy"] = "same-origin"
        # never log query strings or bodies: they can contain patient data
        log.info("%s %s %s %.0fms rid=%s", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - start) * 1000, rid)
        return response

    @app.get("/api/health", tags=["health"])
    def health():
        from app.ml.runtime import runtime_available

        try:
            db_ok = database.ping(database.get_db())
        except RuntimeError:
            db_ok = False
        model_ok = runtime_available()
        return {"data": {"status": "ok" if db_ok and model_ok else "degraded",
                         "database": "ok" if db_ok else "unavailable", "model": "ok" if model_ok else "unavailable",
                         "llm": "configured" if settings.llm_enabled else "fallback"}}

    for r in (auth.router, patients.router, appointments.router, intake.router, prescriptions.router,
              insights.router):
        app.include_router(r)
    if settings.static_dir and Path(settings.static_dir, "index.html").exists():
        mount_spa(app, Path(settings.static_dir))
    return app


def mount_spa(app: FastAPI, root: Path) -> None:
    """Serve the built React app: real files as-is, every other non-API path gets index.html."""
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.exceptions import HTTPException as StarletteHTTPException

    if (root / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=root / "assets"), name="assets")
    root = root.resolve()

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise StarletteHTTPException(404, "Not Found")
        file = (root / path).resolve()
        if path and file.is_file() and root in file.parents:  # e.g. /favicon.svg; no path traversal
            return FileResponse(file)
        return FileResponse(root / "index.html", headers={"Cache-Control": "no-cache"})


app = create_app()
