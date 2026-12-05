"""Pipeline de entrenamiento.

ingest → validate → preprocess → [eda] → features → [optimize] → train → evaluate → [register]
"""

from __future__ import annotations

from sis_mlops.pipelines.steps import (
    EdaStep,
    EvaluateStep,
    FeaturesStep,
    IngestStep,
    OptimizeStep,
    Pipeline,
    PipelineStep,
    PreprocessStep,
    RegisterStep,
    TrainStep,
    ValidateStep,
)


def build_training_pipeline(
    eda: bool = False, optimize: bool = False, register: bool = True, ingest: bool = True
) -> Pipeline:
    steps: list[PipelineStep] = []
    if ingest:
        steps += [IngestStep(), ValidateStep(), PreprocessStep()]
    if eda:
        steps.append(EdaStep())
    steps.append(FeaturesStep())
    if optimize:
        steps.append(OptimizeStep())
    steps += [TrainStep(), EvaluateStep()]
    if register:
        steps.append(RegisterStep())
    return Pipeline("training", steps)
