FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y \
        --no-install-recommends \
        ca-certificates \
        curl \
        docker.io \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-control-plane.txt \
     /app/requirements-control-plane.txt

RUN python -m pip install --upgrade pip \
    && python -m pip install \
        -r /app/requirements-control-plane.txt

COPY backend /app/backend

RUN mkdir -p \
    /app/data \
    /app/.runtime

EXPOSE 8000

HEALTHCHECK \
    --interval=10s \
    --timeout=5s \
    --start-period=30s \
    --retries=6 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers"]

# PUBLIC_LICENSE_APACHE_2_0_V1
COPY LICENSE /app/LICENSE
LABEL org.opencontainers.image.licenses="Apache-2.0"
