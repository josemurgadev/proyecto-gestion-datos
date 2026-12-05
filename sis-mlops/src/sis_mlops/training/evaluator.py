"""Métricas de regresión, baselines, métricas por grupo y gráficos de evaluación.

WAPE es la métrica principal: Σ|y − ŷ| / Σ|y|. Pondera cada error por el volumen real,
así que no la distorsionan las series ínfimas (al contrario de MAPE).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeAlias

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sis_mlops.data import PERIOD_COLUMN
from sis_mlops.logging_config import get_logger
from sis_mlops.training import PREDICTION_COLUMN

logger = get_logger(__name__)

ACTUAL_COLUMN = "real"
NAIVE_COLUMN = "baseline_naive"
SEASONAL_COLUMN = "baseline_seasonal_naive"
HIGHER_IS_BETTER = {"r2"}

ArrayLike: TypeAlias = np.ndarray | pd.Series


def _arrays(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    t, p = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(t - p)))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    t, p = _arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((t - p) ** 2)))


def mape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """MAPE ignorando los reales en cero (indefinido)."""
    t, p = _arrays(y_true, y_pred)
    mask = t != 0
    return float(np.mean(np.abs((t[mask] - p[mask]) / t[mask]))) if mask.any() else float("nan")


def smape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    t, p = _arrays(y_true, y_pred)
    denominator = np.abs(t) + np.abs(p)
    mask = denominator != 0
    return float(np.mean(2 * np.abs(t[mask] - p[mask]) / denominator[mask])) if mask.any() else 0.0


def wape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    t, p = _arrays(y_true, y_pred)
    total = np.sum(np.abs(t))
    return float(np.sum(np.abs(t - p)) / total) if total else float("nan")


def r2(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    t, p = _arrays(y_true, y_pred)
    ss_tot = np.sum((t - t.mean()) ** 2)
    return float(1 - np.sum((t - p) ** 2) / ss_tot) if ss_tot else float("nan")


METRICS: dict[str, Callable[[ArrayLike, ArrayLike], float]] = {
    "mae": mae,
    "rmse": rmse,
    "mape": mape,
    "smape": smape,
    "wape": wape,
    "r2": r2,
}


def compute_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    return {name: fn(y_true, y_pred) for name, fn in METRICS.items()}


def is_better(candidate: float, reference: float, metric: str, tolerance: float = 0.0) -> bool:
    """True si `candidate` mejora a `reference` en más de `tolerance` (relativa)."""
    if np.isnan(reference):
        return True
    if metric in HIGHER_IS_BETTER:
        return candidate > reference * (1 + tolerance)
    return candidate < reference * (1 - tolerance)


class ModelEvaluator:
    """Evalúa las predicciones del periodo de test frente a los baselines."""

    def __init__(self, group_columns: list[str], primary_metric: str) -> None:
        self.group_columns = group_columns
        self.primary_metric = primary_metric

    def evaluate(
        self,
        holdout: pd.DataFrame,
        output_dir: Path,
        feature_importance: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        actual = holdout[ACTUAL_COLUMN]
        results = {
            "model": compute_metrics(actual, holdout[PREDICTION_COLUMN]),
            "baseline_naive": compute_metrics(actual, holdout[NAIVE_COLUMN]),
            "baseline_seasonal_naive": compute_metrics(actual, holdout[SEASONAL_COLUMN]),
        }
        metric = self.primary_metric
        best_baseline = min(
            ("baseline_naive", "baseline_seasonal_naive"), key=lambda k: results[k][metric]
        )
        model_value, baseline_value = results["model"][metric], results[best_baseline][metric]
        improvement = (baseline_value - model_value) / baseline_value if baseline_value else 0.0

        by_group = self.metrics_by_group(holdout)
        by_group.to_csv(output_dir / "metrics_by_group.csv", index=False)
        self._plot_actual_vs_predicted(holdout, output_dir / "real_vs_predicho.png")
        self._plot_residuals(holdout, output_dir / "residuos.png")
        if feature_importance:
            self._plot_importance(feature_importance, output_dir / "importancia_variables.png")

        report = {
            "primary_metric": metric,
            "test_periods": [
                str(holdout[PERIOD_COLUMN].min().date()),
                str(holdout[PERIOD_COLUMN].max().date()),
            ],
            "rows": len(holdout),
            "metrics": results,
            "best_baseline": best_baseline,
            "improvement_vs_best_baseline": improvement,
            "beats_baselines": model_value < baseline_value,
            "worst_groups": by_group.head(5).to_dict(orient="records"),
        }
        (output_dir / "evaluation_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        logger.info(
            "Test: %s modelo %.4f vs %s %.4f (mejora %.1f %%)",
            metric.upper(),
            model_value,
            best_baseline,
            baseline_value,
            improvement * 100,
        )
        return report

    def metrics_by_group(self, holdout: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for key, group in holdout.groupby(self.group_columns, observed=True):
            values = key if isinstance(key, tuple) else (key,)
            row: dict[str, Any] = dict(zip(self.group_columns, values, strict=True))
            row.update(compute_metrics(group[ACTUAL_COLUMN], group[PREDICTION_COLUMN]))
            row["real_total"] = float(group[ACTUAL_COLUMN].sum())
            rows.append(row)
        return pd.DataFrame(rows).sort_values(self.primary_metric, ascending=False)

    @staticmethod
    def _plot_actual_vs_predicted(holdout: pd.DataFrame, path: Path) -> None:
        totals = holdout.groupby(PERIOD_COLUMN)[
            [ACTUAL_COLUMN, PREDICTION_COLUMN, NAIVE_COLUMN, SEASONAL_COLUMN]
        ].sum()
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(totals.index, totals[ACTUAL_COLUMN], marker="o", label="Real", linewidth=2)
        ax.plot(totals.index, totals[PREDICTION_COLUMN], marker="o", label="Modelo")
        ax.plot(totals.index, totals[NAIVE_COLUMN], linestyle="--", label="Naive")
        ax.plot(totals.index, totals[SEASONAL_COLUMN], linestyle=":", label="Seasonal naive")
        ax.set_title("Total mensual en test: real vs predicho")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)

    @staticmethod
    def _plot_residuals(holdout: pd.DataFrame, path: Path) -> None:
        residual = holdout[ACTUAL_COLUMN] - holdout[PREDICTION_COLUMN]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].hist(residual, bins=40, color="#8250df")
        axes[0].set_title("Distribución de residuos")
        axes[1].scatter(holdout[PREDICTION_COLUMN], residual, s=8, alpha=0.5)
        axes[1].axhline(0, color="gray")
        axes[1].set_title("Residuo vs predicción")
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)

    @staticmethod
    def _plot_importance(importance: dict[str, float], path: Path) -> None:
        top = sorted(importance.items(), key=lambda kv: kv[1])[-20:]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh([k for k, _ in top], [v for _, v in top], color="#1f6feb")
        ax.set_title("Importancia de variables")
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)
