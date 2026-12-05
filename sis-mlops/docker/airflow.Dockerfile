# syntax=docker/dockerfile:1.7
# Airflow solo orquesta: los DAGs llaman a la CLI de sis-mlops.
# El paquete va en un entorno virtual propio (/opt/sis-venv) para que sus dependencias
# (MLflow, SQLAlchemy 2) no choquen con las restricciones de Airflow.
FROM apache/airflow:2.10.5-python3.12

USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md /tmp/sis-mlops/
COPY src /tmp/sis-mlops/src
RUN python -m venv /opt/sis-venv \
    && /opt/sis-venv/bin/pip install --no-cache-dir /tmp/sis-mlops \
    && rm -rf /tmp/sis-mlops

COPY main.py /app/main.py
COPY config /app/config
RUN chmod -R a+rX /app /opt/sis-venv

USER airflow
ENV SIS_PROJECT_ROOT=/app \
    SIS_PYTHON=/opt/sis-venv/bin/python \
    MPLCONFIGDIR=/tmp/matplotlib
