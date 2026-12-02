FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    JUPYTER_PORT=8888

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY src ./src

RUN pip install --upgrade pip && \
    pip install -e ".[notebook,kaggle]"

COPY data ./data
COPY notebooks ./notebooks
COPY scripts ./scripts

RUN mkdir -p /app/artifacts && chown -R appuser:appuser /app

USER appuser

EXPOSE 8888

CMD ["sh", "-c", "jupyter lab --ip=0.0.0.0 --port=${JUPYTER_PORT:-8888} --no-browser --ServerApp.root_dir=/app --IdentityProvider.token=${JUPYTER_TOKEN:-cufs-vm-token}"]
