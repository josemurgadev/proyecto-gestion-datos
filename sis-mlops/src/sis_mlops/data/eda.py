"""Análisis exploratorio reproducible: resumen JSON, reporte Markdown y gráficos PNG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sis_mlops.data import PERIOD_COLUMN
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)

MONTH_NAMES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Set", "Oct", "Nov", "Dic"]


class ExploratoryAnalysis:
    """Genera el EDA de la serie mensual preprocesada."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.groups = config.data.columns.group_columns
        self.target = config.data.columns.target_column

    def run(self, monthly: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = self.summarize(monthly)
        figures = [
            self._trend(monthly, output_dir / "01_tendencia_mensual.png"),
            self._seasonality(monthly, output_dir / "02_estacionalidad.png"),
            self._top_groups(monthly, output_dir / "03_top_regiones.png"),
            self._by_level(monthly, output_dir / "04_participacion_nivel.png"),
        ]
        summary["figures"] = [f.name for f in figures]
        (output_dir / "eda_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        (output_dir / "eda_report.md").write_text(self._markdown(summary), encoding="utf-8")
        logger.info("EDA guardado en %s", output_dir)
        return summary

    def summarize(self, monthly: pd.DataFrame) -> dict[str, Any]:
        totals = monthly.groupby(PERIOD_COLUMN)[self.target].sum()
        by_year = monthly.groupby(monthly[PERIOD_COLUMN].dt.year)[self.target].sum()
        series_totals = monthly.groupby(self.groups)[self.target].sum().sort_values()
        zero_share = float((monthly[self.target] == 0).mean())
        return {
            "rows": len(monthly),
            "series": int(monthly.groupby(self.groups).ngroups),
            "first_period": str(totals.index.min().date()),
            "last_period": str(totals.index.max().date()),
            "months": len(totals),
            "total": float(totals.sum()),
            "monthly_mean": float(totals.mean()),
            "monthly_std": float(totals.std()),
            "zero_share": zero_share,
            "total_by_year": {int(k): float(v) for k, v in by_year.items()},
            "smallest_series": {
                " | ".join(map(str, k if isinstance(k, tuple) else (k,))): float(v)
                for k, v in series_totals.head(5).items()
            },
            "largest_series": {
                " | ".join(map(str, k if isinstance(k, tuple) else (k,))): float(v)
                for k, v in series_totals.tail(5).items()
            },
        }

    def _trend(self, monthly: pd.DataFrame, path: Path) -> Path:
        totals = monthly.groupby(PERIOD_COLUMN)[self.target].sum()
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(totals.index, totals.to_numpy() / 1e6, color="#1f6feb", linewidth=1.8)
        ax.set_title("Atenciones mensuales totales (millones)")
        ax.set_xlabel("Periodo")
        ax.set_ylabel("Millones de atenciones")
        ax.grid(alpha=0.3)
        return self._save(fig, path)

    def _seasonality(self, monthly: pd.DataFrame, path: Path) -> Path:
        totals = monthly.groupby(PERIOD_COLUMN)[self.target].sum().to_frame()
        totals["mes"] = totals.index.month
        totals["indice"] = totals[self.target] / totals[self.target].rolling(12, center=True).mean()
        index = totals.groupby("mes")["indice"].mean()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar([MONTH_NAMES[m - 1] for m in index.index], index.to_numpy(), color="#2da44e")
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        ax.set_title("Índice estacional por mes (total / media móvil de 12 meses)")
        ax.set_ylabel("Índice")
        return self._save(fig, path)

    def _top_groups(self, monthly: pd.DataFrame, path: Path) -> Path:
        column = self.groups[0]
        last_year = monthly[PERIOD_COLUMN].dt.year.max()
        recent = monthly.loc[monthly[PERIOD_COLUMN].dt.year == last_year]
        top = recent.groupby(column)[self.target].sum().sort_values().tail(15)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(top.index.astype(str), top.to_numpy() / 1e6, color="#8250df")
        ax.set_title(f"Atenciones por {column} en {last_year} (millones)")
        ax.set_xlabel("Millones de atenciones")
        return self._save(fig, path)

    def _by_level(self, monthly: pd.DataFrame, path: Path) -> Path:
        column = self.groups[-1]
        pivot = monthly.pivot_table(
            index=PERIOD_COLUMN, columns=column, values=self.target, aggfunc="sum"
        )
        share = pivot.div(pivot.sum(axis=1), axis=0)
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.stackplot(share.index, share.T.to_numpy(), labels=share.columns.astype(str))
        ax.set_title(f"Participación por {column}")
        ax.set_ylabel("Proporción")
        ax.legend(loc="upper left", ncol=len(share.columns), fontsize=8)
        return self._save(fig, path)

    @staticmethod
    def _save(fig: plt.Figure, path: Path) -> Path:
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)
        return path

    @staticmethod
    def _markdown(summary: dict[str, Any]) -> str:
        lines = [
            "# Análisis exploratorio · atenciones SIS",
            "",
            f"- Periodo: {summary['first_period']} a {summary['last_period']} "
            f"({summary['months']} meses)",
            f"- Series (región × nivel): {summary['series']}",
            f"- Total de atenciones: {summary['total']:,.0f}",
            f"- Media mensual: {summary['monthly_mean']:,.0f} "
            f"(desvío {summary['monthly_std']:,.0f})",
            f"- Proporción de meses en cero: {summary['zero_share']:.1%}",
            "",
            "## Total por año",
            "",
            "| Año | Atenciones |",
            "|---|---:|",
        ]
        lines += [f"| {y} | {v:,.0f} |" for y, v in summary["total_by_year"].items()]
        lines += ["", "## Series más pequeñas", ""]
        lines += [f"- {k}: {v:,.0f}" for k, v in summary["smallest_series"].items()]
        lines += ["", "## Gráficos", ""]
        lines += [f"![{name}]({name})" for name in summary["figures"]]
        return "\n".join(lines) + "\n"
