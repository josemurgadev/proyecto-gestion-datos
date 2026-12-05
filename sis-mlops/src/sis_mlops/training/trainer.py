"""Estrategias de modelo (Strategy + Factory) y entrenamiento con partición temporal.

Flujo de `ModelTrainer.train`:
1. train → validación con early stopping (el número de árboles lo decide la validación);
2. predicción sobre test y baselines (naive y seasonal naive) para la evaluación;
3. reentrenamiento final con todo el histórico usando el número óptimo de árboles.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from sis_mlops.data import PERIOD_COLUMN
from sis_mlops.exceptions import ConfigurationError, SisMlopsError
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig
from sis_mlops.training import PREDICTION_COLUMN
from sis_mlops.training.evaluator import (
    ACTUAL_COLUMN,
    NAIVE_COLUMN,
    SEASONAL_COLUMN,
    compute_metrics,
)
from sis_mlops.training.split import temporal_split

logger = get_logger(__name__)


# =============================================================================
# Strategy
# =============================================================================


class ModelStrategy(ABC):
    """Contrato común de los algoritmos intercambiables."""

    name: ClassVar[str]
    native_suffix: ClassVar[str | None] = None

    def __init__(
        self, params: dict[str, Any], early_stopping_rounds: int | None, random_state: int
    ) -> None:
        self.params = dict(params)
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        self.model: Any = None

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> ModelStrategy: ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...

    @abstractmethod
    def feature_importance(self) -> dict[str, float]: ...

    @property
    def best_iteration(self) -> int | None:
        return None

    def refit_params(self) -> dict[str, Any]:
        """Parámetros para el reentrenamiento final (sin conjunto de validación)."""
        return dict(self.params)

    def save_native(self, path: Path) -> Path | None:
        """Guarda el modelo en el formato nativo del algoritmo, si tiene uno."""
        return None


class XGBoostStrategy(ModelStrategy):
    name: ClassVar[str] = "xgboost"
    native_suffix: ClassVar[str | None] = ".ubj"

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> XGBoostStrategy:
        from xgboost import XGBRegressor

        use_validation = X_val is not None and y_val is not None
        self.model = XGBRegressor(
            **self.params,
            enable_categorical=True,
            random_state=self.random_state,
            early_stopping_rounds=self.early_stopping_rounds if use_validation else None,
        )
        eval_set = [(X_val, y_val)] if use_validation else None
        self.model.fit(X, y, eval_set=eval_set, verbose=False)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(X), dtype=float)

    @property
    def best_iteration(self) -> int | None:
        if self.model is None or self.early_stopping_rounds is None:
            return None
        try:
            return int(self.model.best_iteration)
        except AttributeError:
            return None

    def refit_params(self) -> dict[str, Any]:
        params = dict(self.params)
        if self.best_iteration is not None:
            params["n_estimators"] = self.best_iteration + 1
        return params

    def feature_importance(self) -> dict[str, float]:
        booster = self.model.get_booster()
        scores = booster.get_score(importance_type="gain")
        total = sum(scores.values()) or 1.0
        return {k: float(v / total) for k, v in sorted(scores.items(), key=lambda kv: -kv[1])}

    def save_native(self, path: Path) -> Path:
        target = path.with_suffix(".ubj")
        self.model.get_booster().save_model(str(target))
        return target


class RandomForestStrategy(ModelStrategy):
    name: ClassVar[str] = "random_forest"

    @staticmethod
    def _prepare(X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for column in X.select_dtypes(include="category").columns:
            X[column] = X[column].cat.codes.astype(float).replace(-1.0, np.nan)
        return X

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> RandomForestStrategy:
        from sklearn.ensemble import RandomForestRegressor

        self.model = RandomForestRegressor(**self.params, random_state=self.random_state)
        self.model.fit(self._prepare(X), y)
        self.feature_names_ = list(X.columns)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(self._prepare(X)), dtype=float)

    def feature_importance(self) -> dict[str, float]:
        pairs = zip(self.feature_names_, self.model.feature_importances_, strict=True)
        return {k: float(v) for k, v in sorted(pairs, key=lambda kv: -kv[1])}


class ModelFactory:
    """Crea la estrategia indicada en `model.algorithm`."""

    _registry: ClassVar[dict[str, type[ModelStrategy]]] = {
        XGBoostStrategy.name: XGBoostStrategy,
        RandomForestStrategy.name: RandomForestStrategy,
    }

    @classmethod
    def create(
        cls,
        algorithm: str,
        params: dict[str, Any],
        early_stopping_rounds: int | None = None,
        random_state: int = 42,
    ) -> ModelStrategy:
        try:
            strategy = cls._registry[algorithm]
        except KeyError as exc:
            raise ConfigurationError(
                f"Algoritmo desconocido '{algorithm}'. Opciones: {sorted(cls._registry)}"
            ) from exc
        return strategy(params, early_stopping_rounds, random_state)

    @classmethod
    def available(cls) -> list[str]:
        return sorted(cls._registry)


# =============================================================================
# Entrenamiento
# =============================================================================


def transform_target(y: pd.Series | np.ndarray, kind: str) -> np.ndarray:
    values = np.asarray(y, dtype=float)
    return np.log1p(np.clip(values, 0, None)) if kind == "log1p" else values


def inverse_target(y: np.ndarray, kind: str) -> np.ndarray:
    values = np.expm1(y) if kind == "log1p" else y
    return np.clip(values, 0, None)  # las atenciones no pueden ser negativas


@dataclass
class TrainingResult:
    strategy: ModelStrategy
    holdout: pd.DataFrame
    test_metrics: dict[str, float]
    params: dict[str, Any]
    best_iteration: int | None
    split: dict[str, str]
    train_rows: int
    feature_importance: dict[str, float] = field(default_factory=dict)


class ModelTrainer:
    def __init__(self, config: AppConfig, params: dict[str, Any]) -> None:
        self.config = config
        self.params = params
        self.group_columns = config.data.columns.group_columns
        self.target = config.data.columns.target_column
        self.transform = config.model.target_transform

    def _create(self, params: dict[str, Any], early_stopping: bool) -> ModelStrategy:
        return ModelFactory.create(
            self.config.model.algorithm,
            params,
            self.config.model.early_stopping_rounds if early_stopping else None,
            self.config.project.random_state,
        )

    def train(self, features: pd.DataFrame, engineer: FeatureEngineer) -> TrainingResult:
        data = features.loc[features[self.target].notna()]
        if data.empty:
            raise SisMlopsError("No hay filas con objetivo para entrenar")
        split = temporal_split(
            data, self.config.split.validation_months, self.config.split.test_months
        )
        logger.info("Partición temporal: %s", split.describe())

        strategy = self._create(self.params, early_stopping=True)
        strategy.fit(
            engineer.matrix(split.train),
            transform_target(split.train[self.target], self.transform),
            engineer.matrix(split.validation),
            transform_target(split.validation[self.target], self.transform),
        )
        logger.info("Early stopping: mejor iteración %s", strategy.best_iteration)

        # Para evaluar en test se entrena con train + validación (mismo número de árboles).
        evaluation_model = self._create(strategy.refit_params(), early_stopping=False)
        train_val = pd.concat([split.train, split.validation])
        evaluation_model.fit(
            engineer.matrix(train_val), transform_target(train_val[self.target], self.transform)
        )
        predictions = inverse_target(
            evaluation_model.predict(engineer.matrix(split.test)), self.transform
        )
        holdout = self._holdout(split.test, predictions, engineer)
        test_metrics = compute_metrics(holdout[ACTUAL_COLUMN], holdout[PREDICTION_COLUMN])
        logger.info(
            "Métricas en test: %s",
            {k: round(v, 4) for k, v in test_metrics.items()},
        )

        final = evaluation_model
        if self.config.model.refit_on_full_data:
            final = self._create(strategy.refit_params(), early_stopping=False)
            final.fit(engineer.matrix(data), transform_target(data[self.target], self.transform))
            logger.info("Reentrenamiento final con todo el histórico (%d filas)", len(data))

        return TrainingResult(
            strategy=final,
            holdout=holdout,
            test_metrics=test_metrics,
            params=strategy.refit_params(),
            best_iteration=strategy.best_iteration,
            split=split.describe(),
            train_rows=len(data),
            feature_importance=final.feature_importance(),
        )

    def _holdout(
        self, test: pd.DataFrame, predictions: np.ndarray, engineer: FeatureEngineer
    ) -> pd.DataFrame:
        horizon = engineer.config.horizon
        holdout = test[[PERIOD_COLUMN, *self.group_columns]].copy()
        for column in self.group_columns:
            holdout[column] = holdout[column].astype(str)
        holdout[ACTUAL_COLUMN] = test[self.target].to_numpy()
        holdout[PREDICTION_COLUMN] = predictions
        holdout[NAIVE_COLUMN] = test[f"lag_{horizon}"].fillna(0).to_numpy()
        holdout[SEASONAL_COLUMN] = test["lag_12"].fillna(0).to_numpy()
        return holdout.reset_index(drop=True)
