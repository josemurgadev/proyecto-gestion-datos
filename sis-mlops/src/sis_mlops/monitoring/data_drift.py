"""Drift de datos entre una ventana de referencia y la ventana actual.

Una variable tiene drift si su PSI supera `psi_threshold` **y** la prueba KS es
significativa (`p < ks_pvalue_threshold`). Se exigen ambas porque con miles de filas KS
sale significativa ante diferencias mínimas. Hay drift global si la proporción de
variables con drift supera `drift_share_threshold`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from sis_mlops.settings import MonitoringConfig


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI con cortes por cuantiles de la referencia."""
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    eps = 1e-6
    ref_share, cur_share = np.clip(ref_share, eps, None), np.clip(cur_share, eps, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


@dataclass
class FeatureDrift:
    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    drifted: bool


@dataclass
class DriftReport:
    reference_rows: int
    current_rows: int
    drift_share: float
    drift_detected: bool
    features: list[FeatureDrift] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DriftDetector:
    def __init__(self, config: MonitoringConfig) -> None:
        self.config = config

    def detect(
        self, reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]
    ) -> DriftReport:
        results = []
        numeric = [c for c in columns if pd.api.types.is_numeric_dtype(reference[c])]
        for column in numeric:
            ref = reference[column].to_numpy(dtype=float)
            cur = current[column].to_numpy(dtype=float)
            psi = population_stability_index(ref, cur)
            ref_clean, cur_clean = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
            if len(ref_clean) and len(cur_clean):
                ks = stats.ks_2samp(ref_clean, cur_clean)
                statistic, pvalue = float(ks.statistic), float(ks.pvalue)
            else:
                statistic, pvalue = float("nan"), float("nan")
            drifted = bool(
                psi > self.config.psi_threshold and pvalue < self.config.ks_pvalue_threshold
            )
            results.append(FeatureDrift(column, psi, statistic, pvalue, drifted))
        share = float(np.mean([r.drifted for r in results])) if results else 0.0
        return DriftReport(
            reference_rows=len(reference),
            current_rows=len(current),
            drift_share=share,
            drift_detected=share > self.config.drift_share_threshold,
            features=sorted(results, key=lambda r: -np.nan_to_num(r.psi)),
        )
