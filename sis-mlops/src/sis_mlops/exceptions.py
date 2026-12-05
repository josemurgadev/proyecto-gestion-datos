"""Jerarquía de excepciones de dominio.

La CLI captura `SisMlopsError`, registra el mensaje y termina con código 1 sin traza:
estos errores describen un problema del usuario o de los datos, no un fallo del código.
"""

from __future__ import annotations

from typing import Any


class SisMlopsError(Exception):
    """Base de todos los errores del proyecto."""


class ConfigurationError(SisMlopsError):
    """Configuración inválida o incompleta (YAML o .env)."""


class DataSourceError(SisMlopsError):
    """No se pudo leer la fuente de datos (MinIO o disco local)."""


class DataValidationError(SisMlopsError):
    """Los datos no cumplen las reglas de calidad. Lleva el reporte de validación."""

    def __init__(self, message: str, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report = report or {}


class ModelNotFoundError(SisMlopsError):
    """No hay modelo entrenado o registrado donde se esperaba."""


class PipelineError(SisMlopsError):
    """Una etapa del pipeline falló. Lleva el nombre de la etapa y la excepción original."""

    def __init__(self, stage: str, original: BaseException) -> None:
        super().__init__(f"La etapa '{stage}' falló: {original}")
        self.stage = stage
        self.original = original
