"""Etapas del pipeline (patrones Pipeline y Dependency Injection).

Cada etapa recibe un `PipelineContext` con la configuración, los hiperparámetros, las
variables de entorno, el estado compartido en memoria y las opciones de la ejecución.
Si lo que necesita no está en memoria, lo lee de disco (`StageStore`), así que cada
etapa se puede ejecutar sola: `python main.py train` usa lo que dejó `features`.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from sis_mlops.exceptions import PipelineError, SisMlopsError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, EnvSettings, HyperparametersConfig

logger = get_logger(__name__)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )


# =============================================================================
# Contexto y almacenamiento entre etapas
# =============================================================================


@dataclass
class PipelineContext:
    config: AppConfig
    hyperparameters: HyperparametersConfig
    settings: EnvSettings
    state: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def store(self) -> StageStore:
        return StageStore(self.config)


class StageStore:
    """Rutas de los artefactos de cada etapa y lectura con mensajes accionables."""

    def __init__(self, config: AppConfig) -> None:
        paths = config.paths
        entity = config.data.columns.target_column
        self.raw = paths.raw / f"{entity}_raw.parquet"
        self.monthly = paths.interim / f"{entity}_mensual.parquet"
        self.features = paths.processed / "features.parquet"
        self.engineer = paths.processed / "feature_engineer.joblib"
        self.models = paths.models
        self.holdout = paths.models / "holdout_predictions.parquet"
        self.experiments = paths.experiments
        self.reports = paths.reports

    def report(self, stage: str) -> Path:
        return self.reports / stage / f"{stage}_report.json"

    @staticmethod
    def require(path: Path, command: str) -> Path:
        if not path.exists():
            raise SisMlopsError(f"No existe {path}. Ejecute primero: python main.py {command}")
        return path

    def read_parquet(self, path: Path, command: str) -> pd.DataFrame:
        return pd.read_parquet(self.require(path, command))

    @staticmethod
    def write_parquet(frame: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        logger.info("Guardado %s (%d filas)", path, len(frame))


# =============================================================================
# Pipeline
# =============================================================================


class PipelineStep(ABC):
    name: str = "step"

    @abstractmethod
    def run(self, context: PipelineContext) -> None: ...


class Pipeline:
    def __init__(self, name: str, steps: list[PipelineStep]) -> None:
        self.name = name
        self.steps = steps

    def run(self, context: PipelineContext) -> PipelineContext:
        logger.info("Pipeline '%s': %s", self.name, " → ".join(s.name for s in self.steps))
        started = time.perf_counter()
        for step in self.steps:
            step_started = time.perf_counter()
            logger.info("▶ %s", step.name)
            try:
                step.run(context)
            except SisMlopsError:
                raise
            except Exception as exc:
                raise PipelineError(step.name, exc) from exc
            logger.info("✔ %s (%.1f s)", step.name, time.perf_counter() - step_started)
        logger.info("Pipeline '%s' terminado en %.1f s", self.name, time.perf_counter() - started)
        return context


# =============================================================================
# Etapas
# =============================================================================


class IngestStep(PipelineStep):
    name = "ingest"

    def run(self, context: PipelineContext) -> None:
        from sis_mlops.data.ingestion import DataIngestor, build_repository

        repository = build_repository(context.config, context.settings)
        data, report = DataIngestor(repository, context.config).run()
        context.store.write_parquet(data, context.store.raw)
        report.save(context.store.report("ingestion"))
        context.state["raw"] = data


class ValidateStep(PipelineStep):
    name = "validate"

    def run(self, context: PipelineContext) -> None:
        from sis_mlops.data.validation import DataValidator
        from sis_mlops.exceptions import DataValidationError

        store = context.store
        raw = context.state.get("raw")
        if raw is None:
            raw = store.read_parquet(store.raw, "ingest")
        report = DataValidator(context.config).validate(raw, raise_on_error=False)
        report.save(store.report("validation"))
        context.state["validation"] = report
        if not report.passed and context.config.data.validation.fail_on_error:
            names = ", ".join(c.name for c in report.errors)
            raise DataValidationError(
                f"Validación fallida ({names}). Detalle en {store.report('validation')}",
                report.to_dict(),
            )


class PreprocessStep(PipelineStep):
    name = "preprocess"

    def run(self, context: PipelineContext) -> None:
        from sis_mlops.data.preprocessing import Preprocessor

        store = context.store
        raw = context.state.get("raw")
        if raw is None:
            raw = store.read_parquet(store.raw, "ingest")
        monthly, report = Preprocessor(context.config).run(raw)
        store.write_parquet(monthly, store.monthly)
        report.save(store.report("preprocessing"))
        context.state["monthly"] = monthly


class EdaStep(PipelineStep):
    name = "eda"

    def run(self, context: PipelineContext) -> None:
        from sis_mlops.data.eda import ExploratoryAnalysis

        store = context.store
        monthly = context.state.get("monthly")
        if monthly is None:
            monthly = store.read_parquet(store.monthly, "preprocess")
        context.state["eda"] = ExploratoryAnalysis(context.config).run(
            monthly, store.reports / "eda"
        )


class FeaturesStep(PipelineStep):
    name = "features"

    def run(self, context: PipelineContext) -> None:
        from sis_mlops.features.feature_engineering import FeatureEngineer

        store = context.store
        monthly = context.state.get("monthly")
        if monthly is None:
            monthly = store.read_parquet(store.monthly, "preprocess")
        cols = context.config.data.columns
        engineer = FeatureEngineer(
            context.config.features,
            cols.group_columns,
            cols.categorical_columns,
            cols.target_column,
        )
        features = engineer.fit_transform(monthly)
        store.write_parquet(features, store.features)
        store.engineer.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(engineer, store.engineer)
        write_json(
            store.report("features"),
            {
                "rows": len(features),
                "features": engineer.feature_names_,
                "n_features": len(engineer.feature_names_),
                "categories": engineer.categories_,
                "max_history": engineer.max_history,
            },
        )
        context.state["features"] = features
        context.state["engineer"] = engineer


def _features_and_engineer(context: PipelineContext) -> tuple[pd.DataFrame, Any]:
    store = context.store
    features = context.state.get("features")
    engineer = context.state.get("engineer")
    if features is None:
        features = store.read_parquet(store.features, "features")
    if engineer is None:
        engineer = joblib.load(store.require(store.engineer, "features"))
    return features, engineer


class OptimizeStep(PipelineStep):
    name = "optimize"

    def run(self, context: PipelineContext) -> None:
        from sis_mlops.training.optimization import HyperparameterOptimizer

        features, engineer = _features_and_engineer(context)
        result = HyperparameterOptimizer(context.config, context.hyperparameters).optimize(
            features,
            engineer,
            n_trials=context.options.get("n_trials"),
            timeout=context.options.get("timeout"),
        )
        result.save(context.store.experiments)
        context.state["optimization"] = result


class TrainStep(PipelineStep):
    name = "train"

    def run(self, context: PipelineContext) -> None:
        from sis_mlops.persistence.joblib_manager import ModelBundle, build_metadata, save_bundle
        from sis_mlops.training.optimization import load_best_params
        from sis_mlops.training.trainer import ModelTrainer

        config, store = context.config, context.store
        features, engineer = _features_and_engineer(context)
        monthly = context.state.get("monthly")
        if monthly is None:
            monthly = store.read_parquet(store.monthly, "preprocess")

        algorithm = config.model.algorithm
        params = dict(context.hyperparameters.for_algorithm(algorithm).params)
        best = (
            load_best_params(store.experiments, algorithm) if config.model.use_best_params else {}
        )
        if best:
            logger.info("Se usan los mejores hiperparámetros de Optuna: %s", best)
        params.update(best)

        result = ModelTrainer(config, params).train(features, engineer)
        training_end = str(monthly["periodo"].max().date())
        metadata = build_metadata(
            algorithm=algorithm,
            params=result.params,
            best_iteration=result.best_iteration,
            used_optuna_params=bool(best),
            target_transform=config.model.target_transform,
            primary_metric=config.evaluation.primary_metric,
            test_metrics=result.test_metrics,
            split=result.split,
            training_start=str(monthly["periodo"].min().date()),
            training_end=training_end,
            train_rows=result.train_rows,
            features=engineer.feature_names_,
            feature_importance=result.feature_importance,
            group_columns=engineer.group_columns,
            target=engineer.target_column,
        )
        bundle = ModelBundle(result.strategy, engineer, monthly, metadata)
        save_bundle(bundle, store.models)
        store.write_parquet(result.holdout, store.holdout)
        write_json(
            store.report("training"),
            {
                k: metadata[k]
                for k in ("algorithm", "params", "best_iteration", "test_metrics", "split")
            },
        )
        context.state["training"] = result
        context.state["bundle"] = bundle


class EvaluateStep(PipelineStep):
    name = "evaluate"

    def run(self, context: PipelineContext) -> None:
        from sis_mlops.persistence.joblib_manager import load_metadata
        from sis_mlops.training.evaluator import ModelEvaluator

        store = context.store
        holdout = store.read_parquet(store.holdout, "train")
        metadata = load_metadata(store.models)
        evaluator = ModelEvaluator(
            context.config.data.columns.group_columns, context.config.evaluation.primary_metric
        )
        context.state["evaluation"] = evaluator.evaluate(
            holdout, store.reports / "evaluation", metadata.get("feature_importance")
        )


class RegisterStep(PipelineStep):
    name = "register"

    def run(self, context: PipelineContext) -> None:
        from sis_mlops.persistence.model_registry import ModelRegistryService

        store = context.store
        store.require(store.models / "model.joblib", "train")
        result = ModelRegistryService(context.config, context.settings).register(store.models)
        write_json(store.report("registry"), result.to_dict())
        context.state["registration"] = result


class PredictStep(PipelineStep):
    name = "predict"

    def run(self, context: PipelineContext) -> None:
        from sis_mlops.inference.predictor import Predictor

        predictor = Predictor.from_registry(context.config)
        horizon = context.options.get("horizon") or context.config.inference.default_horizon
        forecast = predictor.predict(
            horizon=horizon,
            filters=context.options.get("filters"),
            history=context.state.get("monthly"),
        )
        files = predictor.save(forecast, context.store.reports / "predictions", horizon)
        context.state["forecast"] = forecast
        context.state["forecast_files"] = files


class MonitorStep(PipelineStep):
    name = "monitor"

    def run(self, context: PipelineContext) -> None:
        from sis_mlops.data import PERIOD_COLUMN
        from sis_mlops.inference.predictor import Predictor
        from sis_mlops.monitoring.data_drift import DriftDetector
        from sis_mlops.monitoring.model_performance import PerformanceMonitor

        config, store = context.config, context.store
        bundle = Predictor.from_registry(config).bundle
        monthly = context.state.get("monthly")
        if monthly is None:
            monthly = store.read_parquet(store.monthly, "preprocess")
        features = bundle.engineer.transform(monthly)

        window = config.monitoring.current_window_months
        periods = sorted(features[PERIOD_COLUMN].unique())
        current_start = periods[-window]
        reference_start = periods[
            max(0, len(periods) - window - config.monitoring.reference_window_months)
        ]
        reference = features.loc[
            (features[PERIOD_COLUMN] >= reference_start) & (features[PERIOD_COLUMN] < current_start)
        ]
        current = features.loc[features[PERIOD_COLUMN] >= current_start]
        drift = DriftDetector(config.monitoring).detect(
            reference, current, bundle.engineer.feature_names_
        )
        performance = PerformanceMonitor(
            config.evaluation.primary_metric,
            config.monitoring.max_metric_degradation,
            window,
        ).evaluate(bundle, features)

        retrain_needed = drift.drift_detected or performance.degraded
        report = {
            "drift": drift.to_dict(),
            "performance": performance.to_dict(),
            "retrain_needed": retrain_needed,
            "retrained": False,
        }
        logger.info(
            "Monitoreo: drift %.0f %% de variables (%s), %s actual %.4f vs %.4f (%+.1f %%)%s",
            drift.drift_share * 100,
            "DRIFT" if drift.drift_detected else "estable",
            performance.metric,
            performance.current_value,
            performance.reference_value,
            performance.degradation * 100,
            " [in-sample]" if performance.in_sample else "",
        )
        if retrain_needed and context.options.get("retrain"):
            from sis_mlops.pipelines.training_pipeline import build_training_pipeline

            logger.warning("Se requiere reentrenamiento: se ejecuta el pipeline de entrenamiento")
            build_training_pipeline(eda=False, optimize=False, register=True, ingest=False).run(
                context
            )
            report["retrained"] = True
            report["registration"] = context.state["registration"].to_dict()
        write_json(store.report("monitoring"), report)
        context.state["monitoring"] = report
