"""CLI única (`python main.py <comando>`): punto de control de todo el proyecto.

Cada etapa se puede ejecutar sola (lee de disco lo que produjo la anterior) o encadenada
con `pipeline`. Los errores de dominio terminan con código 1 y un mensaje, sin traza.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from sis_mlops import __version__
from sis_mlops.exceptions import SisMlopsError
from sis_mlops.logging_config import get_logger, setup_logging

app = typer.Typer(
    name="sis-mlops",
    help="Pronóstico de atenciones mensuales del SIS con XGBoost (MLOps de extremo a extremo).",
    no_args_is_help=True,
    add_completion=False,
)
logger = get_logger("sis_mlops.cli")


@app.callback()
def _main() -> None:
    from sis_mlops.settings import get_config, get_settings

    try:
        setup_logging(get_settings().log_level, get_config().paths.logs)
    except SisMlopsError as exc:
        setup_logging()
        logger.error("%s", exc)
        raise typer.Exit(code=1) from exc


def _context(**options: Any) -> Any:
    from sis_mlops.pipelines.steps import PipelineContext
    from sis_mlops.settings import get_config, get_hyperparameters, get_settings

    return PipelineContext(
        config=get_config(),
        hyperparameters=get_hyperparameters(),
        settings=get_settings(),
        options={k: v for k, v in options.items() if v is not None},
    )


def _guard(action: Callable[[], Any]) -> Any:
    try:
        return action()
    except SisMlopsError as exc:
        logger.error("%s", exc)
        raise typer.Exit(code=1) from exc


def _run_steps(*names: str, **options: Any) -> Any:
    from sis_mlops.pipelines import steps as s

    available: dict[str, type[s.PipelineStep]] = {
        "ingest": s.IngestStep,
        "validate": s.ValidateStep,
        "preprocess": s.PreprocessStep,
        "eda": s.EdaStep,
        "features": s.FeaturesStep,
        "optimize": s.OptimizeStep,
        "train": s.TrainStep,
        "evaluate": s.EvaluateStep,
        "register": s.RegisterStep,
        "predict": s.PredictStep,
        "monitor": s.MonitorStep,
    }
    pipeline = s.Pipeline(
        names[0] if len(names) == 1 else "custom", [available[n]() for n in names]
    )
    return _guard(lambda: pipeline.run(_context(**options)))


# =============================================================================
# Datos
# =============================================================================


@app.command()
def seed(
    start: str = typer.Option("2017-01", help="Primer mes (YYYY-MM)"),
    end: str = typer.Option("2025-12", help="Último mes (YYYY-MM); llega incompleto"),
    regions: int | None = typer.Option(None, help="Número de regiones (por defecto las 25)"),
    rows_per_series: int = typer.Option(4, help="Filas por serie y mes"),
    clean: bool = typer.Option(True, help="Borrar antes la carpeta de datos de origen"),
) -> None:
    """Genera datos sintéticos con el esquema Silver en paths.source."""
    from sis_mlops.data.synthetic import generate_silver_dataset
    from sis_mlops.settings import get_config

    def action() -> None:
        output = get_config().paths.source
        if clean and output.exists():
            for child in output.iterdir():
                if child.is_dir():
                    shutil.rmtree(child)
        report = generate_silver_dataset(
            output, start=start, end=end, n_regions=regions, rows_per_series=rows_per_series
        )
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))

    _guard(action)


@app.command()
def ingest() -> None:
    """Lee la fuente (MinIO o local) con proyección y pre-agregación mensual."""
    _run_steps("ingest")


@app.command()
def validate() -> None:
    """Valida la calidad de los datos ingeridos y genera el reporte JSON."""
    _run_steps("validate")


@app.command()
def preprocess() -> None:
    """Normaliza, completa meses, descarta el mes incompleto y recorta outliers."""
    _run_steps("preprocess")


@app.command()
def eda() -> None:
    """Análisis exploratorio: resumen JSON, reporte Markdown y gráficos."""
    _run_steps("eda")


@app.command()
def features() -> None:
    """Construye las variables sin fuga de información."""
    _run_steps("features")


# =============================================================================
# Modelo
# =============================================================================


@app.command()
def optimize(
    n_trials: int | None = typer.Option(None, help="Número de trials de Optuna"),
    timeout: int | None = typer.Option(None, help="Tiempo máximo en segundos"),
) -> None:
    """Busca hiperparámetros con Optuna y validación cruzada de ventana expansiva."""
    _run_steps("optimize", n_trials=n_trials, timeout=timeout)


@app.command()
def train() -> None:
    """Entrena con partición temporal, early stopping y reentrenamiento final."""
    _run_steps("train")


@app.command()
def evaluate() -> None:
    """Evalúa en test contra baselines; métricas por grupo y gráficos."""
    _run_steps("evaluate")


@app.command()
def register() -> None:
    """Registra el modelo (local + MLflow) y lo promueve si mejora al champion."""
    context = _run_steps("register")
    typer.echo(json.dumps(context.state["registration"].to_dict(), indent=2, ensure_ascii=False))


@app.command()
def models() -> None:
    """Lista las versiones del registro local."""
    from sis_mlops.persistence.model_registry import LocalModelRegistry
    from sis_mlops.settings import get_config

    registry = LocalModelRegistry(get_config().paths.models / "registry")
    versions = registry.list_versions()
    if not versions:
        typer.echo("El registro está vacío. Ejecute: python main.py register")
        return
    metric = get_config().evaluation.primary_metric
    typer.echo(f"{'versión':<9}{'estado':<12}{'algoritmo':<15}{metric:<10}creado")
    for v in versions:
        mark = "★ " if v["is_champion"] else "  "
        typer.echo(
            f"{mark}v{v['version']:04d}  {v['status']:<12}{v['algorithm']!s:<15}"
            f"{v['metrics'][metric]:<10.4f}{v['created_at'][:19]}"
        )


@app.command()
def promote(version: int = typer.Argument(..., help="Número de versión (p. ej. 2)")) -> None:
    """Promueve manualmente una versión a champion."""
    from sis_mlops.persistence.model_registry import LocalModelRegistry
    from sis_mlops.settings import get_config

    _guard(lambda: LocalModelRegistry(get_config().paths.models / "registry").promote(version))
    typer.echo(f"v{version:04d} es el nuevo champion. Recargue la API: POST /model/reload")


@app.command()
def predict(
    horizon: int | None = typer.Option(None, help="Meses a pronosticar"),
    region: list[str] | None = typer.Option(None, help="Filtrar regiones (repetible)"),
    nivel: list[str] | None = typer.Option(None, help="Filtrar niveles (repetible)"),
    refresh: bool = typer.Option(False, help="Releer la fuente antes de pronosticar"),
) -> None:
    """Pronóstico recursivo multi-mes con el champion."""
    from sis_mlops.pipelines.inference_pipeline import build_inference_pipeline

    filters = {"region": region or [], "nivel_eess": nivel or []}
    context = _guard(
        lambda: build_inference_pipeline(refresh).run(_context(horizon=horizon, filters=filters))
    )
    forecast = context.state["forecast"]
    totals = forecast.groupby("periodo")["prediccion"].sum()
    for period, total in totals.items():
        typer.echo(f"{period:%Y-%m}: {total:,.0f} atenciones")
    typer.echo(f"Archivos: {', '.join(str(p) for p in context.state['forecast_files'])}")


@app.command()
def monitor(
    retrain: bool = typer.Option(False, help="Reentrenar si hay drift o degradación"),
    refresh: bool = typer.Option(False, help="Releer la fuente antes de monitorear"),
) -> None:
    """Drift de datos (PSI + KS) y degradación del modelo."""
    from sis_mlops.pipelines.inference_pipeline import build_monitoring_pipeline

    context = _guard(lambda: build_monitoring_pipeline(refresh).run(_context(retrain=retrain)))
    report = context.state["monitoring"]
    typer.echo(
        json.dumps(
            {
                "drift_share": report["drift"]["drift_share"],
                "drift_detected": report["drift"]["drift_detected"],
                "performance": report["performance"],
                "retrain_needed": report["retrain_needed"],
                "retrained": report["retrained"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


@app.command()
def pipeline(
    eda: bool = typer.Option(False, "--eda", help="Incluir el EDA"),
    optimize: bool = typer.Option(False, "--optimize", help="Incluir Optuna"),
    n_trials: int | None = typer.Option(None, help="Trials de Optuna"),
    register: bool = typer.Option(True, help="Registrar al final"),
) -> None:
    """Pipeline de entrenamiento completo."""
    from sis_mlops.pipelines.training_pipeline import build_training_pipeline

    context = _guard(
        lambda: build_training_pipeline(eda=eda, optimize=optimize, register=register).run(
            _context(n_trials=n_trials)
        )
    )
    if "registration" in context.state:
        typer.echo(
            json.dumps(context.state["registration"].to_dict(), indent=2, ensure_ascii=False)
        )


# =============================================================================
# Servicio e información
# =============================================================================


@app.command()
def serve(
    host: str | None = typer.Option(None, help="Interfaz (por defecto api.host)"),
    port: int | None = typer.Option(None, help="Puerto (por defecto api.port)"),
    reload: bool = typer.Option(False, help="Recarga automática (desarrollo)"),
) -> None:
    """Levanta la API FastAPI con uvicorn."""
    import uvicorn

    from sis_mlops.settings import get_config

    config = get_config()
    uvicorn.run(
        "sis_mlops.api.main:build_app",
        factory=True,
        host=host or config.api.host,
        port=port or config.api.port,
        reload=reload,
    )


@app.command()
def info() -> None:
    """Muestra la configuración efectiva (sin secretos) y el estado del modelo."""
    from sis_mlops.persistence.model_registry import LocalModelRegistry
    from sis_mlops.settings import find_project_root, get_config, get_settings

    config, settings = get_config(), get_settings()
    registry = LocalModelRegistry(config.paths.models / "registry")
    summary = {
        "version": __version__,
        "root": str(find_project_root()),
        "environment": settings.sis_env,
        "data_source": config.data.source,
        "source": (
            f"s3://{config.data.minio.bucket}/{config.data.minio.prefix}"
            if config.data.source == "minio"
            else str(config.paths.source)
        ),
        "algorithm": config.model.algorithm,
        "primary_metric": config.evaluation.primary_metric,
        "mlflow": {"enabled": config.mlflow.enabled, "tracking_uri": settings.mlflow_tracking_uri},
        "champion": registry.champion(),
        "model_trained": Path(config.paths.models / "model.joblib").is_file(),
    }
    typer.echo(json.dumps(summary, indent=2, ensure_ascii=False))
