"""Pronóstico recursivo multi-mes con el modelo champion.

El modelo predice t+1. Para un horizonte H se itera: cada predicción se agrega a la
historia y alimenta los lags del mes siguiente.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from sis_mlops.data import PERIOD_COLUMN
from sis_mlops.exceptions import ModelNotFoundError, SisMlopsError
from sis_mlops.logging_config import get_logger
from sis_mlops.persistence.joblib_manager import ModelBundle, load_bundle
from sis_mlops.persistence.model_registry import LocalModelRegistry
from sis_mlops.settings import AppConfig
from sis_mlops.training import PREDICTION_COLUMN
from sis_mlops.training.trainer import inverse_target

logger = get_logger(__name__)

FORECAST_COLUMN = "pronostico"


def recursive_forecast(
    bundle: ModelBundle, horizon: int, history: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Pronostica `horizon` meses para cada serie activa en el último mes de la historia."""
    engineer = bundle.engineer
    groups = engineer.group_columns
    target = engineer.target_column
    transform = bundle.metadata.get("target_transform", "none")
    data = (history if history is not None else bundle.history)[[PERIOD_COLUMN, *groups, target]]
    data = data.copy()
    for column in groups:
        data[column] = data[column].astype(str)

    last = data[PERIOD_COLUMN].max()
    active = data.loc[data[PERIOD_COLUMN] == last, groups].drop_duplicates()
    outputs = []
    for step in range(1, horizon + 1):
        period = last + pd.DateOffset(months=step)
        future = active.assign(**{PERIOD_COLUMN: period, target: float("nan")})
        frame = engineer.transform(pd.concat([data, future], ignore_index=True), drop_warmup=False)
        rows = frame.loc[frame[PERIOD_COLUMN] == period]
        predictions = inverse_target(bundle.strategy.predict(engineer.matrix(rows)), transform)
        result = rows[[PERIOD_COLUMN, *groups]].copy()
        for column in groups:
            result[column] = result[column].astype(str)
        result[target] = predictions
        data = pd.concat([data, result], ignore_index=True)
        result = result.rename(columns={target: PREDICTION_COLUMN})
        result["paso"] = step
        outputs.append(result)
    return pd.concat(outputs, ignore_index=True)


class Predictor:
    """Carga el champion y produce pronósticos filtrados para publicar."""

    def __init__(self, bundle: ModelBundle, config: AppConfig, source: Path) -> None:
        self.bundle = bundle
        self.config = config
        self.source = source

    @classmethod
    def from_registry(cls, config: AppConfig) -> Predictor:
        """Champion del registro local; si no hay registro, el último modelo entrenado."""
        registry = LocalModelRegistry(config.paths.models / "registry")
        try:
            directory = registry.champion_dir()
        except ModelNotFoundError:
            directory = config.paths.models
            logger.warning(
                "Sin champion registrado: se usa el último modelo entrenado (%s)", directory
            )
        return cls(load_bundle(directory), config, directory)

    def info(self) -> dict[str, Any]:
        meta = self.bundle.metadata
        return {
            "source": str(self.source),
            "algorithm": meta.get("algorithm"),
            "created_at": meta.get("created_at"),
            "training_end": meta.get("training_end"),
            "test_metrics": meta.get("test_metrics"),
            "features": self.bundle.engineer.feature_names_,
            "series": int(self.bundle.history.groupby(self.bundle.engineer.group_columns).ngroups),
            "package_version": meta.get("package_version"),
        }

    def predict(
        self,
        horizon: int | None = None,
        filters: dict[str, list[str]] | None = None,
        history: pd.DataFrame | None = None,
        include_excluded: bool = False,
    ) -> pd.DataFrame:
        inference = self.config.inference
        horizon = horizon or inference.default_horizon
        if not 1 <= horizon <= inference.max_horizon:
            raise SisMlopsError(f"El horizonte debe estar entre 1 y {inference.max_horizon}")
        forecast = recursive_forecast(self.bundle, horizon, history)
        if not include_excluded:
            # Series que se entrenan pero no se publican (p. ej. nivel 0).
            for column, values in inference.exclude_values.items():
                forecast = forecast.loc[~forecast[column].isin([str(v) for v in values])]
        for column, values in (filters or {}).items():
            if values:
                wanted = [str(v).upper() for v in values]
                forecast = forecast.loc[forecast[column].str.upper().isin(wanted)]
        forecast[PREDICTION_COLUMN] = forecast[PREDICTION_COLUMN].round(0)
        return forecast.reset_index(drop=True)

    def save(self, forecast: pd.DataFrame, directory: Path, horizon: int) -> list[Path]:
        directory.mkdir(parents=True, exist_ok=True)
        first = forecast[PERIOD_COLUMN].min()
        stem = f"forecast_{first:%Y%m}_h{horizon}"
        csv, parquet = directory / f"{stem}.csv", directory / f"{stem}.parquet"
        out = forecast.copy()
        out[PERIOD_COLUMN] = out[PERIOD_COLUMN].dt.strftime("%Y-%m")
        out.to_csv(csv, index=False)
        forecast.to_parquet(parquet, index=False)
        logger.info("Pronóstico guardado en %s (%d filas)", csv, len(forecast))
        return [csv, parquet]
