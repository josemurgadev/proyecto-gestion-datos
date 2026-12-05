"""Pipelines de inferencia y de monitoreo.

inference  = [ingest → validate → preprocess] → predict
monitoring = [ingest → validate → preprocess] → monitor (→ reentrenamiento si corresponde)

Con `refresh=True` se vuelve a leer la fuente: el pronóstico parte del último mes
disponible y no del último mes con que se entrenó el modelo.
"""

from __future__ import annotations

from sis_mlops.pipelines.steps import (
    IngestStep,
    MonitorStep,
    Pipeline,
    PipelineStep,
    PredictStep,
    PreprocessStep,
    ValidateStep,
)


def _refresh_steps() -> list[PipelineStep]:
    return [IngestStep(), ValidateStep(), PreprocessStep()]


def build_inference_pipeline(refresh: bool = False) -> Pipeline:
    steps = _refresh_steps() if refresh else []
    return Pipeline("inference", [*steps, PredictStep()])


def build_monitoring_pipeline(refresh: bool = False) -> Pipeline:
    steps = _refresh_steps() if refresh else []
    return Pipeline("monitoring", [*steps, MonitorStep()])
