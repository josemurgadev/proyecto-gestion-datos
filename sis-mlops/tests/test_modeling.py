"""Pruebas de variables, partición, estrategias, métricas, registro y configuración."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sis_mlops.data import PERIOD_COLUMN
from sis_mlops.exceptions import ConfigurationError, ModelNotFoundError
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.persistence.model_registry import LocalModelRegistry
from sis_mlops.settings import AppConfig, FeaturesConfig, load_config
from sis_mlops.training.evaluator import compute_metrics, is_better, mape, wape
from sis_mlops.training.split import expanding_window_folds, temporal_split
from sis_mlops.training.trainer import ModelFactory

from .conftest import PROJECT_ROOT, make_settings


def _monthly(months: int = 48, series: int = 3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    periods = pd.date_range("2020-01-01", periods=months, freq="MS")
    frames = []
    for i in range(series):
        values = 1000 * (i + 1) + 50 * np.sin(np.arange(months) * 2 * np.pi / 12)
        frames.append(
            pd.DataFrame(
                {
                    PERIOD_COLUMN: periods,
                    "region": f"R{i}",
                    "nivel_eess": "I",
                    "atenciones": values + rng.normal(0, 10, months),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _engineer(config: AppConfig) -> FeatureEngineer:
    cols = config.data.columns
    return FeatureEngineer(
        config.features, cols.group_columns, cols.categorical_columns, cols.target_column
    )


# ----------------------------------------------------------------- variables


def test_features_have_no_leakage(config: AppConfig) -> None:
    monthly = _monthly()
    engineer = _engineer(config)
    features = engineer.fit_transform(monthly)

    series = monthly.loc[monthly["region"] == "R0"].set_index(PERIOD_COLUMN)["atenciones"]
    row = features.loc[(features["region"] == "R0")].iloc[5]
    period = row[PERIOD_COLUMN]
    assert row["lag_1"] == pytest.approx(series[period - pd.DateOffset(months=1)])
    assert row["lag_12"] == pytest.approx(series[period - pd.DateOffset(months=12)])
    expected_mean = series[:period].iloc[-4:-1].mean()  # 3 meses previos, sin el actual
    assert row["roll_mean_3"] == pytest.approx(expected_mean)

    # Cambiar el valor del mes t no altera ninguna variable del mes t.
    altered = monthly.copy()
    mask = (altered["region"] == "R0") & (altered[PERIOD_COLUMN] == period)
    altered.loc[mask, "atenciones"] = 1e9
    again = engineer.transform(altered)
    row_again = again.loc[(again["region"] == "R0") & (again[PERIOD_COLUMN] == period)].iloc[0]
    for name in engineer.feature_names_:
        assert row_again[name] == row[name] or (pd.isna(row_again[name]) and pd.isna(row[name]))


def test_features_drop_warmup_and_keep_categories(config: AppConfig) -> None:
    engineer = _engineer(config)
    features = engineer.fit_transform(_monthly(months=30))
    assert features["lag_12"].notna().all()
    assert features.groupby("region", observed=True).size().tolist() == [18, 18, 18]
    assert isinstance(features["region"].dtype, pd.CategoricalDtype)
    assert engineer.categories_["region"] == ["R0", "R1", "R2"]


def test_features_config_requires_baseline_lags() -> None:
    with pytest.raises(ValueError, match="12"):
        FeaturesConfig(lags=[1, 2, 3])
    with pytest.raises(ValueError, match="fuga"):
        FeaturesConfig(horizon=2, lags=[1, 2, 12])


# ----------------------------------------------------------------- partición


def test_temporal_split_is_ordered_and_disjoint() -> None:
    data = _monthly(months=40)
    split = temporal_split(data, validation_months=6, test_months=6)
    assert split.train[PERIOD_COLUMN].max() < split.validation[PERIOD_COLUMN].min()
    assert split.validation[PERIOD_COLUMN].max() < split.test[PERIOD_COLUMN].min()
    assert split.test[PERIOD_COLUMN].nunique() == 6
    assert len(split.train) + len(split.validation) + len(split.test) == len(data)


def test_expanding_window_folds_grow() -> None:
    folds = expanding_window_folds(_monthly(months=40), n_folds=3, fold_months=6)
    sizes = [len(train) for train, _ in folds]
    assert sizes == sorted(sizes) and len(set(sizes)) == 3
    for train, valid in folds:
        assert train[PERIOD_COLUMN].max() < valid[PERIOD_COLUMN].min()


# ----------------------------------------------------------------- métricas


def test_metrics_known_values() -> None:
    y, p = np.array([100.0, 200.0, 0.0]), np.array([110.0, 190.0, 5.0])
    assert wape(y, p) == pytest.approx(25 / 300)
    assert mape(y, p) == pytest.approx(0.075)  # ignora el real en cero
    metrics = compute_metrics(y, y)
    assert metrics["wape"] == 0 and metrics["r2"] == 1


def test_is_better_respects_direction_and_tolerance() -> None:
    assert is_better(0.05, 0.06, "wape")
    assert not is_better(0.059, 0.06, "wape", tolerance=0.05)
    assert is_better(0.95, 0.90, "r2")


# ----------------------------------------------------------------- estrategias


@pytest.mark.parametrize("algorithm", ["xgboost", "random_forest"])
def test_strategies_fit_and_predict(config: AppConfig, algorithm: str) -> None:
    engineer = _engineer(config)
    features = engineer.fit_transform(_monthly())
    X, y = engineer.matrix(features), features["atenciones"].to_numpy()
    params = {"n_estimators": 30} if algorithm == "random_forest" else {"n_estimators": 50}
    model = ModelFactory.create(algorithm, params, early_stopping_rounds=None)
    predictions = model.fit(X, y).predict(X)
    assert predictions.shape == y.shape
    assert np.mean(np.abs(predictions - y)) / np.mean(y) < 0.1
    assert set(model.feature_importance()) <= set(engineer.feature_names_)


def test_factory_rejects_unknown_algorithm() -> None:
    with pytest.raises(ConfigurationError, match="Algoritmo desconocido"):
        ModelFactory.create("lightgbm", {})


# ----------------------------------------------------------------- registro


def _fake_model(directory: Path, wape_value: float) -> Path:
    directory.mkdir(parents=True)
    (directory / "model.joblib").write_bytes(b"x")
    metadata = {"algorithm": "xgboost", "test_metrics": {"wape": wape_value, "r2": 0.9}}
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return directory


def test_registry_champion_challenger(tmp_path: Path) -> None:
    registry = LocalModelRegistry(tmp_path / "registry")
    with pytest.raises(ModelNotFoundError):
        registry.champion_dir()

    first = registry.register(_fake_model(tmp_path / "a", 0.08), "wape", 0.0)
    assert first.promoted and first.version == 1

    worse = registry.register(_fake_model(tmp_path / "b", 0.09), "wape", 0.0)
    assert not worse.promoted and registry.champion() == 1

    better = registry.register(_fake_model(tmp_path / "c", 0.05), "wape", 0.0)
    assert better.promoted and registry.champion() == 3
    assert (registry.champion_dir() / "metadata.json").is_file()

    registry.promote(2)
    statuses = {v["version"]: v["status"] for v in registry.list_versions()}
    assert statuses == {1: "archived", 2: "champion", 3: "archived"}
    with pytest.raises(ModelNotFoundError):
        registry.promote(99)


# ----------------------------------------------------------------- configuración


def test_config_rejects_unknown_keys(tmp_path: Path) -> None:
    text = (PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8")
    broken = tmp_path / "config.yaml"
    broken.write_text(
        text.replace("  horizon: 1", "  horizon: 1\n  horizonte: 3"), encoding="utf-8"
    )
    with pytest.raises(ConfigurationError, match="horizonte"):
        load_config(broken, root=tmp_path, settings=make_settings())


def test_environment_overrides_yaml(tmp_path: Path) -> None:
    settings = make_settings(sis_data_source="minio", sis_mlflow_enabled=True)
    config = load_config(PROJECT_ROOT / "config" / "config.yaml", root=tmp_path, settings=settings)
    assert config.data.source == "minio"
    assert config.mlflow.enabled
    assert config.paths.models == tmp_path / "models"
