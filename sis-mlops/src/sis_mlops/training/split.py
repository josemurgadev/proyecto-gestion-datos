"""Partición temporal (nunca aleatoria) y validación cruzada de ventana expansiva."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from sis_mlops.data import PERIOD_COLUMN
from sis_mlops.exceptions import SisMlopsError


@dataclass
class TemporalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def describe(self) -> dict[str, str]:
        def span(frame: pd.DataFrame) -> str:
            return f"{frame[PERIOD_COLUMN].min().date()} a {frame[PERIOD_COLUMN].max().date()}"

        return {
            "train": span(self.train),
            "validation": span(self.validation),
            "test": span(self.test),
        }


def _periods(data: pd.DataFrame) -> list[pd.Timestamp]:
    return sorted(data[PERIOD_COLUMN].unique())


def temporal_split(data: pd.DataFrame, validation_months: int, test_months: int) -> TemporalSplit:
    """train → validación (early stopping) → test, por bloques de meses consecutivos."""
    periods = _periods(data)
    if len(periods) < validation_months + test_months + 6:
        raise SisMlopsError(
            f"Hay {len(periods)} meses con variables: no alcanzan para validación "
            f"({validation_months}), test ({test_months}) y al menos 6 de entrenamiento"
        )
    test_start = periods[-test_months]
    val_start = periods[-(test_months + validation_months)]
    period = data[PERIOD_COLUMN]
    return TemporalSplit(
        train=data.loc[period < val_start],
        validation=data.loc[(period >= val_start) & (period < test_start)],
        test=data.loc[period >= test_start],
    )


def expanding_window_folds(
    data: pd.DataFrame, n_folds: int, fold_months: int
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Folds de ventana expansiva: el entrenamiento crece, la validación es el bloque siguiente."""
    periods = _periods(data)
    needed = n_folds * fold_months + 6
    if len(periods) < needed:
        raise SisMlopsError(
            f"Se necesitan {needed} meses para {n_folds} folds y hay {len(periods)}"
        )
    folds = []
    for fold in range(n_folds, 0, -1):
        val_start = periods[-fold * fold_months]
        val_end_index = len(periods) - (fold - 1) * fold_months
        val_end = periods[val_end_index - 1]
        period = data[PERIOD_COLUMN]
        folds.append(
            (data.loc[period < val_start], data.loc[(period >= val_start) & (period <= val_end)])
        )
    return folds
