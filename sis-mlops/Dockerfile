# syntax=docker/dockerfile:1.7
# Imagen de sis-mlops: API (por defecto) y trainer (python main.py <comando>).

ARG PYTHON_VERSION=3.12

# -----------------------------------------------------------------------------
# builder: compila la rueda del paquete y de sus dependencias
# -----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS builder
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip wheel --wheel-dir /wheels .

# -----------------------------------------------------------------------------
# runtime
# -----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime

# UID del usuario de la aplicación: debe coincidir con el dueño de las carpetas montadas
# (datasets, models, reports...). 1000 por defecto; en el VPS, el de josemurga (1001).
ARG APP_UID=1000

LABEL org.opencontainers.image.title="sis-mlops" \
      org.opencontainers.image.description="Pronóstico de atenciones mensuales del SIS con XGBoost" \
      org.opencontainers.image.source="https://github.com/josemurgadev/proyecto-gestion-datos" \
      org.opencontainers.image.version="0.1.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SIS_PROJECT_ROOT=/app \
    SIS_ENV=production \
    MPLCONFIGDIR=/tmp/matplotlib

# libgomp1: OpenMP para XGBoost; curl: healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --uid "${APP_UID}" --create-home --shell /usr/sbin/nologin appuser

WORKDIR /app
COPY --from=builder /wheels /wheels
RUN pip install /wheels/*.whl && rm -rf /wheels

COPY main.py ./
COPY config ./config
RUN mkdir -p datasets/source datasets/raw datasets/interim datasets/processed \
        models experiments reports logs \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["python", "main.py", "serve"]
