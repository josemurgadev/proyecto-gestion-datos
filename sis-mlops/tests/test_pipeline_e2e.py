"""Pruebas de extremo a extremo: pipeline completo, pronóstico, monitoreo y API."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from sis_mlops.api.main import create_app
from sis_mlops.exceptions import DataValidationError, SisMlopsError
from sis_mlops.pipelines.inference_pipeline import (
    build_inference_pipeline,
    build_monitoring_pipeline,
)
from sis_mlops.pipelines.steps import PipelineContext, TrainStep
from sis_mlops.pipelines.training_pipeline import build_training_pipeline

from .conftest import make_settings

pytestmark = pytest.mark.integration


def test_training_pipeline_produces_all_artifacts(trained_context: PipelineContext) -> None:
    store = trained_context.store
    for path in (
        store.raw,
        store.monthly,
        store.features,
        store.engineer,
        store.models / "model.joblib",
        store.models / "model.ubj",
        store.models / "metadata.json",
        store.holdout,
        store.report("ingestion"),
        store.report("validation"),
        store.report("preprocessing"),
        store.report("features"),
        store.report("training"),
        store.report("registry"),
        store.reports / "evaluation" / "evaluation_report.json",
        store.reports / "evaluation" / "metrics_by_group.csv",
        store.reports / "eda" / "eda_report.md",
        store.models / "registry" / "v0001" / "model.joblib",
    ):
        assert path.exists(), f"falta {path}"

    registration = trained_context.state["registration"]
    assert registration.promoted and registration.version == 1

    evaluation = json.loads(
        (store.reports / "evaluation" / "evaluation_report.json").read_text(encoding="utf-8")
    )
    assert set(evaluation["metrics"]) == {"model", "baseline_naive", "baseline_seasonal_naive"}
    assert 0 <= evaluation["metrics"]["model"]["wape"] < 0.5


def test_stage_without_previous_output_suggests_command(context: PipelineContext) -> None:
    with pytest.raises(SisMlopsError, match=r"python main.py features"):
        TrainStep().run(context)


def test_validation_failure_stops_pipeline(context: PipelineContext) -> None:
    context.config.data.validation.min_months = 500
    with pytest.raises(DataValidationError, match="cobertura_temporal"):
        build_training_pipeline().run(context)
    assert context.store.report("validation").is_file()  # el reporte se guarda igual


def test_forecast_excludes_unpublished_series(trained_context: PipelineContext) -> None:
    trained_context.options = {"horizon": 3}
    build_inference_pipeline().run(trained_context)
    forecast = trained_context.state["forecast"]

    assert forecast["paso"].tolist().count(1) == 12  # 4 regiones × 3 niveles publicados
    assert "0" not in set(forecast["nivel_eess"])  # nivel 0: se entrena, no se publica
    assert (forecast["prediccion"] >= 0).all()
    assert str(forecast["periodo"].min().date()) == "2023-12-01"
    assert trained_context.state["forecast_files"][0].name == "forecast_202312_h3.csv"


def test_monitoring_reports_drift_and_performance(trained_context: PipelineContext) -> None:
    trained_context.options = {"retrain": False}
    build_monitoring_pipeline().run(trained_context)
    report = trained_context.state["monitoring"]
    assert report["performance"]["in_sample"] is True
    assert 0 <= report["drift"]["drift_share"] <= 1
    assert report["retrained"] is False


def test_api_endpoints(trained_context: PipelineContext) -> None:
    settings = make_settings(api_key=SecretStr("clave-de-prueba"))
    app = create_app(trained_context.config, settings)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health == {
            "status": "ok",
            "model_loaded": True,
            "version": health["version"],
            "environment": "test",
        }

        info = client.get("/model/info").json()
        assert info["algorithm"] == "xgboost"
        assert "lag_12" in info["features"]

        response = client.post("/predict", json={"horizon": 2, "nivel_eess": ["I"]})
        assert response.status_code == 200
        body = response.json()
        assert body["rows"] == 8  # 4 regiones × 1 nivel × 2 meses
        assert set(body["total_by_period"]) == {"2023-12", "2024-01"}

        assert client.post("/predict", json={"horizon": 99}).status_code == 422
        assert client.post("/model/reload").status_code == 401
        reload = client.post("/model/reload", headers={"X-API-Key": "clave-de-prueba"})
        assert reload.status_code == 200 and reload.json()["reloaded"] is True


def test_api_without_model_returns_503(context: PipelineContext) -> None:
    app = create_app(context.config, make_settings())
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.get("/model/info").status_code == 503
        root = client.get("/", follow_redirects=False)
        assert root.status_code == 307 and root.headers["location"] == "/docs"
