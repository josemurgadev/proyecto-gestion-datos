"""Logging centralizado: consola (stderr) y archivo rotativo en `logs/sis_mlops.log`."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_FILE_NAME = "sis_mlops.log"
NOISY_LOGGERS = ("urllib3", "botocore", "matplotlib", "alembic", "PIL", "git", "httpx", "optuna")

_configured = False


def setup_logging(level: str = "INFO", log_dir: Path | None = None) -> None:
    """Configura el logger raíz una sola vez por proceso."""
    global _configured  # noqa: PLW0603
    root = logging.getLogger()
    root.setLevel(level.upper())
    if _configured:
        return
    formatter = logging.Formatter(LOG_FORMAT)

    # La consola de Windows usa cp1252: se fuerza UTF-8 para las tildes de los logs.
    reconfigure = getattr(sys.stderr, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / LOG_FILE_NAME, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.captureWarnings(True)
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Devuelve el logger del módulo (`logger = get_logger(__name__)`)."""
    return logging.getLogger(name)
