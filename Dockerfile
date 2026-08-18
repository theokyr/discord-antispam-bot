FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ANTISCAM_CONFIG_PATH=/app/config/defaults.toml \
    ANTISCAM_DB_PATH=/data/antiscam.sqlite \
    ANTISCAM_LOG_DIR=/logs \
    HOME=/tmp \
    XDG_CACHE_HOME=/models/.cache \
    PADDLEOCR_HOME=/models/paddleocr

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libzbar0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md constraints.txt ./
COPY src ./src
COPY config ./config
COPY fixtures ./fixtures

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir . -c constraints.txt

RUN mkdir -p /data /logs /models \
    && useradd --system --create-home --home-dir /home/antiscam antiscam \
    && chown -R antiscam:antiscam /data /logs /models /app /home/antiscam

USER antiscam

CMD ["antiscam-bot"]
