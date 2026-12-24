# syntax=docker/dockerfile:1.7
# Day 64 hardened multi-stage image for the Day 63 clinical agent FastAPI service.
# Simulated data only. Secrets are never baked into the image.

# ---------- Stage 1: builder (compiles and installs dependencies) ----------
FROM python:3.12.8-slim-bookworm AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
COPY requirements.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# ---------- Stage 2: slim runtime (no compilers, no pip cache) ----------
FROM python:3.12.8-slim-bookworm AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    APP_VERSION=2.1.0 \
    LOG_LEVEL=INFO \
    PORT=8000

# Create an unprivileged system user (UID 10001) for the application
RUN groupadd --system --gid 10001 appgroup \
    && useradd --system --uid 10001 --gid appgroup --no-create-home --shell /usr/sbin/nologin appuser

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appgroup app.py config.py logging_utils.py ./
COPY --chown=appuser:appgroup agent.py controls.py privacy.py schemas.py clinical_data.py tracer.py ./

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status == 200 else 1)"]

CMD ["uvicorn", "app:hardened_app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
