"""Validación de calidad de los datos ingeridos.

Cada regla produce un `CheckResult`. Las de severidad `error` hacen fallar el pipeline
si `data.validation.fail_on_error` es true; las de severidad `warning` solo se reportan.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from sis_mlops.exceptions import DataValidationError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)

Severity = Literal["error", "warning"]


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: Severity
    detail: str
    value: Any = None


@dataclass
class ValidationReport:
    passed: bool
    checks: list[CheckResult]
    summary: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def errors(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed and c.severity == "error"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )


class DataValidator:
    """Aplica las reglas de `data.validation` a los datos ingeridos."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.rules = config.data.validation
        cols = config.data.columns
        self.year = cols.year_column
        self.month = cols.month_column
        self.groups = cols.group_columns
        self.target = cols.target_column

    def validate(self, data: pd.DataFrame, raise_on_error: bool | None = None) -> ValidationReport:
        checks: list[CheckResult] = [self._required_columns(data)]
        summary: dict[str, Any] = {"rows": len(data), "columns": list(data.columns)}
        if checks[0].passed:
            periods = self._periods(data)
            checks += [
                self._min_rows(data),
                *self._nulls(data),
                self._period_values(data, periods),
                self._target(data),
                self._duplicates(data),
                *self._coverage(periods),
            ]
            valid = periods.dropna()
            summary.update(
                {
                    "first_period": str(valid.min().date()) if len(valid) else None,
                    "last_period": str(valid.max().date()) if len(valid) else None,
                    "months": int(valid.nunique()),
                    "series": int(data.groupby(self.groups).ngroups),
                    "target_total": float(pd.to_numeric(data[self.target], errors="coerce").sum()),
                }
            )

        report = ValidationReport(
            passed=not any(not c.passed and c.severity == "error" for c in checks),
            checks=checks,
            summary=summary,
        )
        for check in checks:
            log = (
                logger.info
                if check.passed
                else (logger.error if check.severity == "error" else logger.warning)
            )
            log(
                "[%s] %s: %s",
                "OK" if check.passed else check.severity.upper(),
                check.name,
                check.detail,
            )

        should_raise = self.rules.fail_on_error if raise_on_error is None else raise_on_error
        if should_raise and not report.passed:
            names = ", ".join(c.name for c in report.errors)
            raise DataValidationError(f"Validación fallida: {names}", report.to_dict())
        return report

    # -------------------------------------------------------------------------
    # Reglas
    # -------------------------------------------------------------------------

    def _required_columns(self, data: pd.DataFrame) -> CheckResult:
        required = [self.year, self.month, *self.groups, self.target]
        missing = [c for c in required if c not in data.columns]
        return CheckResult(
            "columnas_requeridas",
            not missing,
            "error",
            "todas presentes" if not missing else f"faltan {missing}",
            missing,
        )

    def _min_rows(self, data: pd.DataFrame) -> CheckResult:
        ok = len(data) >= self.rules.min_rows
        return CheckResult(
            "filas_minimas",
            ok,
            "error",
            f"{len(data)} filas (mínimo {self.rules.min_rows})",
            len(data),
        )

    def _nulls(self, data: pd.DataFrame) -> list[CheckResult]:
        results = []
        for column in [self.year, self.month, *self.groups, self.target]:
            series = data[column]
            null = series.isna() | (series.astype(str).str.strip() == "")
            ratio = float(null.mean()) if len(data) else 0.0
            results.append(
                CheckResult(
                    f"nulos_{column}",
                    ratio <= self.rules.max_null_ratio,
                    "error",
                    f"{ratio:.2%} vacíos (máximo {self.rules.max_null_ratio:.0%})",
                    ratio,
                )
            )
        return results

    def _periods(self, data: pd.DataFrame) -> pd.Series:
        year = pd.to_numeric(data[self.year], errors="coerce")
        month = pd.to_numeric(data[self.month], errors="coerce")
        valid = year.between(1990, 2100) & month.between(1, 12)
        periods = pd.to_datetime(
            {"year": year.where(valid), "month": month.where(valid), "day": 1}, errors="coerce"
        )
        return pd.Series(periods, index=data.index)

    def _period_values(self, data: pd.DataFrame, periods: pd.Series) -> CheckResult:
        ratio = float(periods.isna().mean()) if len(data) else 0.0
        return CheckResult(
            "periodo_valido",
            ratio <= self.rules.max_null_ratio,
            "error",
            f"{ratio:.2%} de filas con año/mes inválido",
            ratio,
        )

    def _target(self, data: pd.DataFrame) -> CheckResult:
        target = pd.to_numeric(data[self.target], errors="coerce")
        non_numeric = int(target.isna().sum())
        negative = int((target < 0).sum())
        ok = non_numeric == 0 and (self.rules.allow_negative_target or negative == 0)
        return CheckResult(
            "objetivo_numerico_no_negativo",
            ok,
            "error",
            f"{non_numeric} no numéricos, {negative} negativos",
            {"non_numeric": non_numeric, "negative": negative},
        )

    def _duplicates(self, data: pd.DataFrame) -> CheckResult:
        keys = [self.year, self.month, *self.groups]
        ratio = float(data.duplicated(subset=keys).mean()) if len(data) else 0.0
        return CheckResult(
            "duplicados",
            ratio <= self.rules.max_duplicate_ratio,
            "error",
            f"{ratio:.2%} de claves duplicadas",
            ratio,
        )

    def _coverage(self, periods: pd.Series) -> list[CheckResult]:
        valid = periods.dropna()
        months = int(valid.nunique())
        coverage = CheckResult(
            "cobertura_temporal",
            months >= self.rules.min_months,
            "error",
            f"{months} meses (mínimo {self.rules.min_months})",
            months,
        )
        if not months:
            return [coverage]
        expected = pd.date_range(valid.min(), valid.max(), freq="MS")
        missing = sorted(set(expected) - set(valid.unique()))
        continuity = CheckResult(
            "continuidad_temporal",
            not missing,
            "warning",
            "sin meses faltantes" if not missing else f"{len(missing)} meses sin datos",
            [str(m.date()) for m in missing],
        )
        return [coverage, continuity]
