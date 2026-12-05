"""Optimización de hiperparámetros con Optuna (TPE + MedianPruner).

La función objetivo es la métrica principal promediada sobre folds de ventana expansiva.
El periodo de test queda fuera de la búsqueda: optimizar sobre él sería fuga de información.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from sis_mlops.data import PERIOD_COLUMN
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, HyperparametersConfig, SearchParam
from sis_mlops.training.evaluator import HIGHER_IS_BETTER, METRICS
from sis_mlops.training.split import expanding_window_folds
from sis_mlops.training.trainer import ModelFactory, inverse_target, transform_target

logger = get_logger(__name__)


@dataclass
class OptimizationResult:
    algorithm: str
    metric: str
    best_value: float
    best_params: dict[str, Any]
    n_trials: int
    trials: pd.DataFrame

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "algorithm": self.algorithm,
            "metric": self.metric,
            "best_value": self.best_value,
            "best_params": self.best_params,
            "n_trials": self.n_trials,
        }
        (directory / "best_params.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        self.trials.to_csv(directory / "optuna_trials.csv", index=False)


def suggest(trial: Any, name: str, spec: SearchParam) -> Any:
    if spec.type == "categorical":
        return trial.suggest_categorical(name, spec.choices)
    if spec.type == "int":
        return trial.suggest_int(name, int(spec.low or 0), int(spec.high or 0), log=spec.log)
    return trial.suggest_float(name, float(spec.low or 0), float(spec.high or 0), log=spec.log)


class HyperparameterOptimizer:
    def __init__(self, config: AppConfig, hyperparameters: HyperparametersConfig) -> None:
        self.config = config
        self.hyperparameters = hyperparameters
        self.algorithm = config.model.algorithm
        self.metric = config.evaluation.primary_metric
        self.target = config.data.columns.target_column

    def optimize(
        self,
        features: pd.DataFrame,
        engineer: FeatureEngineer,
        n_trials: int | None = None,
        timeout: int | None = None,
    ) -> OptimizationResult:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        spec = self.hyperparameters.for_algorithm(self.algorithm)
        n_trials = n_trials or self.hyperparameters.optimization.n_trials
        timeout = timeout or self.hyperparameters.optimization.timeout_seconds

        data = features.loc[features[self.target].notna()]
        # Se excluye el periodo de test de la búsqueda.
        periods = sorted(data[PERIOD_COLUMN].unique())
        test_start = periods[-self.config.split.test_months]
        search_data = data.loc[data[PERIOD_COLUMN] < test_start]
        folds = expanding_window_folds(
            search_data, self.config.split.cv_folds, self.config.split.validation_months
        )
        prepared = [
            (
                engineer.matrix(train),
                transform_target(train[self.target], self.config.model.target_transform),
                engineer.matrix(valid),
                valid[self.target].to_numpy(dtype=float),
            )
            for train, valid in folds
        ]
        metric_fn = METRICS[self.metric]
        direction: Literal["minimize", "maximize"] = (
            "maximize" if self.metric in HIGHER_IS_BETTER else "minimize"
        )

        def objective(trial: Any) -> float:
            params = dict(spec.params)
            params.update({name: suggest(trial, name, s) for name, s in spec.search_space.items()})
            scores = []
            for step, (X_tr, y_tr, X_va, y_va) in enumerate(prepared):
                model = ModelFactory.create(
                    self.algorithm,
                    params,
                    self.config.model.early_stopping_rounds,
                    self.config.project.random_state,
                )
                model.fit(
                    X_tr, y_tr, X_va, transform_target(y_va, self.config.model.target_transform)
                )
                preds = inverse_target(model.predict(X_va), self.config.model.target_transform)
                scores.append(metric_fn(y_va, preds))
                trial.report(float(np.mean(scores)), step)
                if trial.should_prune():
                    raise optuna.TrialPruned
            if model.best_iteration is not None:
                trial.set_user_attr("n_estimators", model.best_iteration + 1)
            return float(np.mean(scores))

        study = optuna.create_study(
            direction=direction,
            sampler=optuna.samplers.TPESampler(seed=self.config.project.random_state),
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
            study_name=f"{self.config.project.name}-{self.algorithm}",
        )
        logger.info(
            "Optuna: %d trials, %d folds, métrica %s (%s)",
            n_trials,
            len(folds),
            self.metric,
            direction,
        )
        study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)

        best = study.best_trial
        best_params = dict(best.params)
        if "n_estimators" in best.user_attrs:
            # Se guarda el tope original: early stopping vuelve a decidir al entrenar.
            best_params["n_estimators_cv"] = best.user_attrs["n_estimators"]
        logger.info("Mejor %s en CV: %.4f con %s", self.metric, best.value, best.params)
        return OptimizationResult(
            algorithm=self.algorithm,
            metric=self.metric,
            best_value=float(best.value or 0.0),
            best_params=best_params,
            n_trials=len(study.trials),
            trials=study.trials_dataframe(),
        )


def load_best_params(directory: Path, algorithm: str) -> dict[str, Any]:
    """Lee `best_params.json` si existe y corresponde al algoritmo; si no, devuelve {}."""
    path = directory / "best_params.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("algorithm") != algorithm:
        logger.warning("best_params.json es de '%s': se ignora", payload.get("algorithm"))
        return {}
    return {k: v for k, v in payload.get("best_params", {}).items() if k != "n_estimators_cv"}
