# syntax=docker/dockerfile:1.7
# Servidor de MLflow: backend SQLite en volumen y artefactos servidos por el propio
# servidor (--serve-artifacts) en un volumen local o en MinIO (s3://...).
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1

# Mismos techos que el paquete: MLflow 2.x no arranca con SQLAlchemy 2.1.
RUN pip install "mlflow>=2.16,<3" "sqlalchemy>=2.0,<2.1" "boto3>=1.34" \
    && apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

ARG APP_UID=1000
RUN useradd --uid "${APP_UID}" --create-home --shell /usr/sbin/nologin mlflow \
    && mkdir -p /mlflow/artifacts && chown -R mlflow:mlflow /mlflow
USER mlflow
WORKDIR /mlflow
EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=5 \
    CMD curl -fsS http://127.0.0.1:5000/health || exit 1

CMD ["sh", "-c", "mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:////mlflow/mlflow.db --artifacts-destination ${MLFLOW_ARTIFACTS_DESTINATION:-/mlflow/artifacts} --serve-artifacts"]
