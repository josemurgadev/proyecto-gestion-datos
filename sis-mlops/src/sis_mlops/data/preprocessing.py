"""Preprocesamiento: de los datos ingeridos a una serie mensual limpia por grupo.

Pasos, en orden:
1. Normalizar texto (mayúsculas, espacios, tildes; vacíos → `unknown_label`).
2. Construir el periodo (año + mes) y descartar filas inválidas, reportándolas.
3. Excluir valores configurados y volver a agregar por periodo × grupo.
4. Completar los meses sin registros con 0.
5. Descartar el último mes si está incompleto.
6. Recortar outliers por serie (IQR).
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from sis_mlops.data import PERIOD_COLUMN
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)


@dataclass
class PreprocessingReport:
    rows_in: int = 0
    rows_out: int = 0
    invalid_period_rows: int = 0
    excluded_rows: int = 0
    duplicates_removed: int = 0
    filled_months: int = 0
    dropped_last_month: str | None = None
    outliers_clipped: int = 0
    series: int = 0
    first_period: str | None = None
    last_period: str | None = None
    normalized_values: dict[str, int] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )


def normalize_text(value: object, strip_accents: bool = True, unknown: str = "DESCONOCIDO") -> str:
    """Normaliza un valor de texto: mayúsculas, sin espacios dobles y, opcionalmente, sin tildes."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return unknown
    text = " ".join(str(value).strip().upper().split())
    if strip_accents:
        text = "".join(
            c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
        )
    return text or unknown


class Preprocessor:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.params = config.preprocessing
        cols = config.data.columns
        self.year = cols.year_column
        self.month = cols.month_column
        self.groups = cols.group_columns
        self.target = cols.target_column

    def run(self, data: pd.DataFrame) -> tuple[pd.DataFrame, PreprocessingReport]:
        report = PreprocessingReport(rows_in=len(data))
        frame = data.copy()
        if self.params.drop_duplicates:
            # Antes de normalizar: después, ÁNCASH y ANCASH con el mismo conteo parecerían
            # duplicados y se perdería volumen.
            frame = frame.drop_duplicates()
            report.duplicates_removed = report.rows_in - len(frame)
        frame = self._normalize(frame, report)
        frame = self._build_period(frame, report)
        frame = self._exclude(frame, report)
        frame = self._aggregate(frame, report)
        if self.params.fill_missing_months:
            frame = self._fill_missing_months(frame, report)
        if self.params.drop_incomplete_last_month:
            frame = self._drop_incomplete_last_month(frame, report)
        if self.params.outliers.method == "iqr":
            frame = self._clip_outliers(frame, report)

        frame = frame.sort_values([*self.groups, PERIOD_COLUMN]).reset_index(drop=True)
        report.rows_out = len(frame)
        report.series = int(frame.groupby(self.groups).ngroups)
        report.first_period = str(frame[PERIOD_COLUMN].min().date())
        report.last_period = str(frame[PERIOD_COLUMN].max().date())
        logger.info(
            "Preprocesamiento: %d → %d filas, %d series, %s a %s",
            report.rows_in,
            report.rows_out,
            report.series,
            report.first_period,
            report.last_period,
        )
        return frame, report

    def _normalize(self, frame: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
        for column in self.groups:
            before = frame[column].astype(str).nunique()
            frame[column] = frame[column].map(
                lambda v: normalize_text(v, self.params.strip_accents, self.params.unknown_label)
            )
            # Cuántos valores distintos se unificaron (p. ej. ÁNCASH + ANCASH → 1).
            report.normalized_values[column] = int(before - frame[column].nunique())
        frame[self.target] = pd.to_numeric(frame[self.target], errors="coerce")
        return frame

    def _build_period(self, frame: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
        year = pd.to_numeric(frame[self.year], errors="coerce")
        month = pd.to_numeric(frame[self.month], errors="coerce")
        valid = year.between(1990, 2100) & month.between(1, 12) & frame[self.target].notna()
        report.invalid_period_rows = int((~valid).sum())
        frame = frame.loc[valid].copy()
        frame[PERIOD_COLUMN] = pd.to_datetime(
            {"year": year[valid].astype(int), "month": month[valid].astype(int), "day": 1}
        )
        return frame

    def _exclude(self, frame: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
        mask = pd.Series(False, index=frame.index)
        for column, values in self.params.exclude_values.items():
            if column in frame.columns:
                mask |= frame[column].isin([normalize_text(v) for v in values])
        report.excluded_rows = int(mask.sum())
        return frame.loc[~mask]

    def _aggregate(self, frame: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
        keys = [PERIOD_COLUMN, *self.groups]
        return frame.groupby(keys, as_index=False)[self.target].sum()

    def _fill_missing_months(
        self, frame: pd.DataFrame, report: PreprocessingReport
    ) -> pd.DataFrame:
        last = frame[PERIOD_COLUMN].max()
        filled = []
        for key, series in frame.groupby(self.groups, sort=True):
            index = pd.date_range(series[PERIOD_COLUMN].min(), last, freq="MS")
            complete = series.set_index(PERIOD_COLUMN).reindex(index)
            report.filled_months += int(complete[self.target].isna().sum())
            complete[self.target] = complete[self.target].fillna(0.0)
            values = key if isinstance(key, tuple) else (key,)
            for column, value in zip(self.groups, values, strict=True):
                complete[column] = value
            filled.append(complete.rename_axis(PERIOD_COLUMN).reset_index())
        return pd.concat(filled, ignore_index=True)

    def _drop_incomplete_last_month(
        self, frame: pd.DataFrame, report: PreprocessingReport
    ) -> pd.DataFrame:
        totals = frame.groupby(PERIOD_COLUMN)[self.target].sum().sort_index()
        if len(totals) < 13:
            return frame
        last_period, last_total = totals.index[-1], totals.iloc[-1]
        reference = totals.iloc[-13:-1].median()
        if reference > 0 and last_total < self.params.incomplete_month_ratio * reference:
            report.dropped_last_month = str(last_period.date())
            logger.warning(
                "Último mes %s incompleto (%.0f vs mediana %.0f): se descarta",
                last_period.date(),
                last_total,
                reference,
            )
            return frame.loc[frame[PERIOD_COLUMN] != last_period]
        return frame

    def _clip_outliers(self, frame: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
        factor = self.params.outliers.factor
        grouped = frame.groupby(self.groups)[self.target]
        q1 = grouped.transform(lambda s: s.quantile(0.25))
        q3 = grouped.transform(lambda s: s.quantile(0.75))
        iqr = q3 - q1
        lower = (q1 - factor * iqr).clip(lower=0)
        upper = q3 + factor * iqr
        clipped = frame[self.target].clip(lower=lower, upper=upper)
        report.outliers_clipped = int((clipped != frame[self.target]).sum())
        frame = frame.copy()
        frame[self.target] = clipped
        return frame
