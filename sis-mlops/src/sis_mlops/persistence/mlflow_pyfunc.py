"""Envoltorio pyfunc de MLflow para servir el bundle desde el Model Registry.

Entrada: DataFrame con una columna `horizon` (se usa el primer valor).
Salida: DataFrame con el pronóstico por periodo y grupo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from mlflow.pyfunc import PythonModel


class SisForecastModel(PythonModel):
    def load_context(self, context: Any) -> None:
        from sis_mlops.persistence.joblib_manager import load_bundle

        self.bundle = load_bundle(Path(context.artifacts["bundle_dir"]))

    def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> pd.DataFrame:
        from sis_mlops.inference.predictor import recursive_forecast

        horizon = int(model_input["horizon"].iloc[0]) if "horizon" in model_input else 1
        return recursive_forecast(self.bundle, horizon)
