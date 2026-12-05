"""Degradación del modelo: métrica en datos recientes vs métrica de test al entrenar.

Lo ideal es evaluar meses posteriores al entrenamiento (`training_end`). Si todavía no
llegaron datos nuevos, se evalúa la última ventana y el reporte lo marca como
`in_sample` (optimista: el modelo final se reentrenó con esos meses).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from sis_mlops.data import PERIOD_COLUMN
from sis_mlops.persistence.joblib_manager import ModelBundle
from sis_mlops.training.evaluator import HIGHER_IS_BETTER, METRICS
from sis_mlops.training.trainer import inverse_target


@dataclass
class PerformanceReport:
    metric: str
    reference_value: float
    current_value: float
    degradation: float
    degraded: bool
    in_sample: bool
    periods: list[str]
    rows: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PerformanceMonitor:
    def __init__(self, metric: str, max_degradation: float, window_months: int) -> None:
        self.metric = metric
        self.max_degradation = max_degradation
        self.window_months = window_months

    def current_window(
        self, features: pd.DataFrame, training_end: str | None
    ) -> tuple[pd.DataFrame, bool]:
        periods = sorted(features[PERIOD_COLUMN].unique())
        if training_end:
            newer = features.loc[features[PERIOD_COLUMN] > pd.Timestamp(training_end)]
            if not newer.empty:
                return newer, False
        start = periods[-self.window_months]
        return features.loc[features[PERIOD_COLUMN] >= start], True

    def evaluate(self, bundle: ModelBundle, features: pd.DataFrame) -> PerformanceReport:
        target = bundle.engineer.target_column
        data = features.loc[features[target].notna()]
        window, in_sample = self.current_window(data, bundle.metadata.get("training_end"))
        transform = bundle.metadata.get("target_transform", "none")
        predictions = inverse_target(
            bundle.strategy.predict(bundle.engineer.matrix(window)), transform
        )
        current = METRICS[self.metric](window[target], predictions)
        reference = float(bundle.metadata["test_metrics"][self.metric])
        if self.metric in HIGHER_IS_BETTER:
            degradation = (reference - current) / abs(reference) if reference else 0.0
        else:
            degradation = (current - reference) / abs(reference) if reference else 0.0
        return PerformanceReport(
            metric=self.metric,
            reference_value=reference,
            current_value=float(current),
            degradation=float(degradation),
            degraded=degradation > self.max_degradation,
            in_sample=in_sample,
            periods=[
                str(window[PERIOD_COLUMN].min().date()),
                str(window[PERIOD_COLUMN].max().date()),
            ],
            rows=len(window),
        )
