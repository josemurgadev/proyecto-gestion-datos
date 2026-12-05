"""Esquemas de entrada y salida de la API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok"])
    model_loaded: bool
    version: str
    environment: str


class ModelInfoResponse(BaseModel):
    source: str
    algorithm: str | None
    created_at: str | None
    training_end: str | None
    test_metrics: dict[str, float] | None
    features: list[str]
    series: int
    package_version: str | None


class PredictRequest(BaseModel):
    horizon: int | None = Field(
        default=None,
        ge=1,
        description="Meses a pronosticar (por defecto inference.default_horizon)",
    )
    region: list[str] | None = Field(default=None, examples=[["LIMA", "CUSCO"]])
    nivel_eess: list[str] | None = Field(default=None, examples=[["I", "II"]])


class ForecastItem(BaseModel):
    periodo: str = Field(examples=["2026-01"])
    region: str
    nivel_eess: str
    paso: int
    prediccion: float


class PredictResponse(BaseModel):
    horizon: int
    rows: int
    model_training_end: str | None
    total_by_period: dict[str, float]
    predictions: list[ForecastItem]


class ReloadResponse(BaseModel):
    reloaded: bool
    model: dict[str, Any]
