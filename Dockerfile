# Multi-stage build. The model is trained during the image build so the
# running container does not depend on a developer machine.
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_HOME=/app \
    IRIS_ENV=production \
    IRIS_LOG_JSON=true \
    IRIS_LOG_LEVEL=INFO \
    IRIS_MODEL_PATH=/app/models/iris_logreg.json \
    IRIS_LOG_DIR=/app/logs

WORKDIR ${APP_HOME}

RUN groupadd --system app && useradd --system --gid app --create-home app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY scripts ./scripts
COPY pyproject.toml .

RUN python -m scripts.train \
    && mkdir -p /app/logs \
    && chown -R app:app /app

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

LABEL org.opencontainers.image.title="iris-logistic-api" \
      org.opencontainers.image.description="Iris logistic regression classification API" \
      org.opencontainers.image.source="https://github.com/Karthik-932006/iris-logistic-regression" \
      org.opencontainers.image.licenses="MIT"
