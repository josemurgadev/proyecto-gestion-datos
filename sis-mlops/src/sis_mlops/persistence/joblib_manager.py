"""Guardar y cargar el bundle completo del modelo.

Un bundle es todo lo necesario para predecir sin volver a leer el data lake:
- `model.joblib`: estrategia entrenada + transformador de variables + historia mensual;
- `model.ubj`: booster de XGBoost en formato nativo (portable, sin pickle);
- `metadata.json`: métricas, parámetros, variables, fechas y versiones.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from sis_mlops import __version__
from sis_mlops.exceptions import ModelNotFoundError
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.logging_config import get_logger
from sis_mlops.training.trainer import ModelStrategy

logger = get_logger(__name__)

BUNDLE_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
NATIVE_STEM = "model"


@dataclass
class ModelBundle:
    strategy: ModelStrategy
    engineer: FeatureEngineer
    history: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)


def build_metadata(**values: Any) -> dict[str, Any]:
    import sklearn
    import xgboost

    return {
        "created_at": datetime.now(UTC).isoformat(),
        "package_version": __version__,
        "python": platform.python_version(),
        "libraries": {
            "pandas": pd.__version__,
            "xgboost": xgboost.__version__,
            "scikit-learn": sklearn.__version__,
        },
        **values,
    }


def save_bundle(bundle: ModelBundle, directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = {"bundle": directory / BUNDLE_FILE, "metadata": directory / METADATA_FILE}
    joblib.dump(bundle, paths["bundle"], compress=3)
    native = bundle.strategy.save_native(directory / NATIVE_STEM)
    if native is not None:
        paths["native"] = native
    paths["metadata"].write_text(
        json.dumps(bundle.metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    logger.info("Modelo guardado en %s (%s)", directory, ", ".join(p.name for p in paths.values()))
    return paths


def load_bundle(directory: Path) -> ModelBundle:
    path = directory / BUNDLE_FILE
    if not path.is_file():
        raise ModelNotFoundError(
            f"No existe {path}. Ejecute primero: python main.py train (y register)"
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise ModelNotFoundError(f"{path} no contiene un ModelBundle válido")
    return bundle


def load_metadata(directory: Path) -> dict[str, Any]:
    path = directory / METADATA_FILE
    if not path.is_file():
        raise ModelNotFoundError(f"No existe {path}. Ejecute primero: python main.py train")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data
