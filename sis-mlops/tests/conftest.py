"""Fixtures con configuración aislada en un directorio temporal.

Las pruebas nunca tocan datasets/, models/ ni reports/ del proyecto: cada sesión genera
sus propios datos sintéticos (mismo esquema que Silver) en `tmp_path`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sis_mlops.data.synthetic import generate_silver_dataset
from sis_mlops.pipelines.steps import PipelineContext
from sis_mlops.settings import (
    AppConfig,
    EnvSettings,
    HyperparametersConfig,
    load_config,
    load_hyperparameters,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_settings(**overrides: object) -> EnvSettings:
    values: dict[str, object] = {"sis_env": "test", "sis_data_source": "local"}
    values.update(overrides)
    return EnvSettings(_env_file=None, **values)  # type: ignore[arg-type]


def make_config(root: Path) -> AppConfig:
    settings = make_settings()
    config = load_config(PROJECT_ROOT / "config" / "config.yaml", root=root, settings=settings)
    config.mlflow.enabled = False
    config.artifacts.upload_to_minio = False
    config.split.cv_folds = 2
    config.data.validation.min_rows = 50
    config.inference.default_horizon = 2
    return config


def make_hyperparameters() -> HyperparametersConfig:
    hyper = load_hyperparameters(
        PROJECT_ROOT / "config" / "hyperparameters.yaml", root=PROJECT_ROOT
    )
    hyper.models["xgboost"].params.update({"n_estimators": 120, "learning_rate": 0.1, "n_jobs": 2})
    hyper.models["random_forest"].params.update({"n_estimators": 30, "n_jobs": 2})
    hyper.optimization.n_trials = 3
    hyper.optimization.timeout_seconds = 120
    return hyper


def seed_source(config: AppConfig) -> None:
    generate_silver_dataset(
        config.paths.source,
        start="2019-01",
        end="2023-12",
        n_regions=4,
        rows_per_series=2,
        rows_per_file=1_000,
        seed=7,
    )


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    return make_config(tmp_path)


@pytest.fixture
def seeded_config(config: AppConfig) -> AppConfig:
    seed_source(config)
    return config


@pytest.fixture
def context(seeded_config: AppConfig) -> PipelineContext:
    return PipelineContext(seeded_config, make_hyperparameters(), make_settings())


@pytest.fixture(scope="module")
def trained_context(tmp_path_factory: pytest.TempPathFactory) -> PipelineContext:
    """Proyecto entrenado y registrado una vez por módulo (las pruebas e2e lo comparten)."""
    from sis_mlops.pipelines.training_pipeline import build_training_pipeline

    root = tmp_path_factory.mktemp("proyecto")
    config = make_config(root)
    seed_source(config)
    context = PipelineContext(config, make_hyperparameters(), make_settings())
    build_training_pipeline(eda=True, optimize=False, register=True).run(context)
    return context
