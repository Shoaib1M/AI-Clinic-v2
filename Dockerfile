# One image for hosting (Render, Fly, any Docker host): the API serves the built website,
# so the browser talks to a single origin and the session cookie stays first-party.

# 1) build the React app
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# 2) the API with ONNX Runtime (no PyTorch / XGBoost needed to serve)
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    APP_ENV=production STATIC_DIR=/app/static
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
WORKDIR /app/backend
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project
COPY backend/app ./app
COPY backend/artifacts ./artifacts
COPY --from=web /web/dist /app/static
RUN useradd --create-home --uid 10001 clinic && chown -R clinic /app
USER clinic
EXPOSE 8000
# one worker: the model takes ~340 MB, which fits a 512 MB free instance once, not twice
CMD ["sh", "-c", ".venv/bin/uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips '*'"]
