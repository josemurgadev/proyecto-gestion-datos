"""Registro de modelos champion/challenger.

- `LocalModelRegistry`: carpetas `models/registry/vNNNN/` + `registry.json`. Siempre activo:
  la API sirve el champion desde aquí, sin depender de servicios externos.
- `MLflowModelRegistry` (Adapter): registra la corrida y el modelo en MLflow y le asigna el
  alias `champion` cuando se promueve.
- `ModelRegistryService` (Facade): registro local + MLflow + copia de artefactos en MinIO.

Regla de gobierno: un challenger se promueve solo si mejora la métrica principal del
champion en más de `evaluation.promotion_tolerance`.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sis_mlops.exceptions import ModelNotFoundError, SisMlopsError
from sis_mlops.logging_config import get_logger
from sis_mlops.persistence.joblib_manager import load_metadata
from sis_mlops.settings import AppConfig, EnvSettings
from sis_mlops.training.evaluator import is_better

logger = get_logger(__name__)

REGISTRY_FILE = "registry.json"
MODEL_FILES = ("model.joblib", "model.ubj", "metadata.json", "holdout_predictions.parquet")


@dataclass
class RegistrationResult:
    version: int
    promoted: bool
    reason: str
    champion: int | None
    metric: str
    value: float
    champion_value: float | None
    mlflow: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LocalModelRegistry:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.file = root / REGISTRY_FILE

    # ---------------------------------------------------------------- estado

    def _load(self) -> dict[str, Any]:
        if not self.file.is_file():
            return {"champion": None, "versions": []}
        data: dict[str, Any] = json.loads(self.file.read_text(encoding="utf-8"))
        return data

    def _save(self, state: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.file.write_text(
            json.dumps(state, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )

    @staticmethod
    def version_name(version: int) -> str:
        return f"v{version:04d}"

    def version_dir(self, version: int) -> Path:
        return self.root / self.version_name(version)

    def list_versions(self) -> list[dict[str, Any]]:
        state = self._load()
        return [{**v, "is_champion": v["version"] == state["champion"]} for v in state["versions"]]

    def champion(self) -> int | None:
        champion: int | None = self._load()["champion"]
        return champion

    def champion_dir(self) -> Path:
        version = self.champion()
        if version is None:
            raise ModelNotFoundError(
                "No hay champion en el registro. Ejecute: python main.py register"
            )
        return self.version_dir(version)

    # ------------------------------------------------------------- operaciones

    def register(self, source: Path, metric: str, tolerance: float) -> RegistrationResult:
        metadata = load_metadata(source)
        value = float(metadata["test_metrics"][metric])
        state = self._load()
        version = max((v["version"] for v in state["versions"]), default=0) + 1
        target = self.version_dir(version)
        target.mkdir(parents=True, exist_ok=False)
        for name in MODEL_FILES:
            if (source / name).is_file():
                shutil.copy2(source / name, target / name)

        champion = state["champion"]
        champion_value: float | None = None
        if champion is None:
            promoted, reason = True, "primer modelo registrado"
        else:
            champion_entry = next(v for v in state["versions"] if v["version"] == champion)
            champion_value = float(champion_entry["metrics"][metric])
            promoted = is_better(value, champion_value, metric, tolerance)
            reason = (
                f"{metric} {value:.4f} {'mejora' if promoted else 'no mejora'} "
                f"al champion v{champion:04d} ({champion_value:.4f})"
            )

        state["versions"].append(
            {
                "version": version,
                "created_at": datetime.now(UTC).isoformat(),
                "algorithm": metadata.get("algorithm"),
                "metrics": metadata["test_metrics"],
                "training_end": metadata.get("training_end"),
                "status": "champion" if promoted else "challenger",
            }
        )
        if promoted:
            for entry in state["versions"]:
                if entry["version"] == champion:
                    entry["status"] = "archived"
            state["champion"] = version
        self._save(state)
        logger.info(
            "Registrada %s: %s → %s",
            self.version_name(version),
            reason,
            "PROMOVIDA" if promoted else "challenger",
        )
        return RegistrationResult(
            version, promoted, reason, state["champion"], metric, value, champion_value
        )

    def promote(self, version: int) -> None:
        state = self._load()
        versions = {v["version"]: v for v in state["versions"]}
        if version not in versions:
            raise ModelNotFoundError(f"No existe la versión {version}. Vea: python main.py models")
        for entry in state["versions"]:
            if entry["version"] == state["champion"]:
                entry["status"] = "archived"
        versions[version]["status"] = "champion"
        state["champion"] = version
        self._save(state)
        logger.info("Promovida manualmente %s a champion", self.version_name(version))


class MLflowModelRegistry:
    """Adapter sobre MLflow: corrida con parámetros y métricas + Model Registry con alias."""

    def __init__(self, config: AppConfig, settings: EnvSettings) -> None:
        import mlflow

        self.config = config.mlflow
        self.mlflow = mlflow
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(self.config.experiment_name)

    def register(self, model_dir: Path, metadata: dict[str, Any], promote: bool) -> dict[str, Any]:
        from mlflow import MlflowClient

        from sis_mlops.persistence.mlflow_pyfunc import SisForecastModel

        mlflow = self.mlflow
        with mlflow.start_run(run_name=f"{metadata.get('algorithm')}-{metadata.get('created_at')}"):
            mlflow.log_params(dict(metadata.get("params", {})))
            mlflow.log_metrics({f"test_{k}": float(v) for k, v in metadata["test_metrics"].items()})
            mlflow.set_tags({"algorithm": str(metadata.get("algorithm")), "promoted": str(promote)})
            for name in ("metadata.json", "model.ubj"):
                if (model_dir / name).is_file():
                    mlflow.log_artifact(str(model_dir / name))
            info = mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=SisForecastModel(),
                artifacts={"bundle_dir": str(model_dir)},
                registered_model_name=self.config.registered_model_name,
            )
            run_id = mlflow.active_run().info.run_id

        client = MlflowClient()
        versions = client.search_model_versions(f"run_id='{run_id}'")
        version = versions[0].version if versions else None
        if promote and version is not None:
            client.set_registered_model_alias(
                self.config.registered_model_name, self.config.champion_alias, version
            )
        logger.info("MLflow: corrida %s, versión %s del modelo", run_id, version)
        return {"run_id": run_id, "model_uri": info.model_uri, "version": version}


class ModelRegistryService:
    """Fachada: registro local + MLflow + subida de artefactos a MinIO."""

    def __init__(self, config: AppConfig, settings: EnvSettings) -> None:
        self.config = config
        self.settings = settings
        self.local = LocalModelRegistry(config.paths.models / "registry")

    def register(self, model_dir: Path) -> RegistrationResult:
        evaluation = self.config.evaluation
        result = self.local.register(
            model_dir, evaluation.primary_metric, evaluation.promotion_tolerance
        )
        version_dir = self.local.version_dir(result.version)

        if self.config.mlflow.enabled:
            try:
                registry = MLflowModelRegistry(self.config, self.settings)
                result.mlflow = registry.register(
                    version_dir, load_metadata(version_dir), result.promoted
                )
            except Exception as exc:
                if self.config.mlflow.required:
                    raise SisMlopsError(f"No se pudo registrar en MLflow: {exc}") from exc
                logger.warning(
                    "MLflow no disponible, se continúa solo con el registro local: %s", exc
                )

        if self.config.artifacts.upload_to_minio:
            from sis_mlops.data.minio_client import MinioStorage

            try:
                storage = MinioStorage(self.settings)
                prefix = f"{self.config.artifacts.prefix}{self.local.version_name(result.version)}"
                storage.upload_directory(self.config.artifacts.bucket, prefix, version_dir)
            except Exception as exc:
                logger.warning("No se pudieron subir los artefactos a MinIO: %s", exc)
        return result
