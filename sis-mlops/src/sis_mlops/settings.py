"""Configuración tipada (patrón Configuration).

- Comportamiento: `config/config.yaml` y `config/hyperparameters.yaml`, versionados.
- Secretos y entorno: variables de entorno / `.env`, nunca en el código ni en el YAML.

Cada sección del YAML es un modelo Pydantic con `extra="forbid"`: una clave mal escrita
falla al cargar en lugar de ignorarse en silencio.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from sis_mlops.exceptions import ConfigurationError

DEFAULT_CONFIG_FILE = Path("config") / "config.yaml"
DEFAULT_HYPERPARAMETERS_FILE = Path("config") / "hyperparameters.yaml"

MetricName = Literal["mae", "rmse", "mape", "smape", "wape", "r2"]
AlgorithmName = Literal["xgboost", "random_forest"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# =============================================================================
# Secciones de config.yaml
# =============================================================================


class ProjectConfig(_StrictModel):
    name: str
    version: str
    random_state: int = 42


class PathsConfig(_StrictModel):
    source: Path
    raw: Path
    interim: Path
    processed: Path
    models: Path
    experiments: Path
    reports: Path
    logs: Path

    def resolved(self, root: Path) -> PathsConfig:
        """Devuelve las rutas absolutas respecto de la raíz del proyecto."""
        values = {
            name: (value if value.is_absolute() else root / value)
            for name, value in self.model_dump().items()
        }
        return PathsConfig(**values)


class MinioSourceConfig(_StrictModel):
    bucket: str
    prefix: str


class LocalSourceConfig(_StrictModel):
    pattern: str = "**/*.parquet"


class ColumnsConfig(_StrictModel):
    year_column: str
    month_column: str
    target_column: str
    group_columns: list[str] = Field(min_length=1)
    categorical_columns: list[str] = Field(default_factory=list)
    monthly_target: str

    @property
    def source_columns(self) -> list[str]:
        """Columnas que se leen de la fuente (proyección)."""
        return [self.year_column, self.month_column, *self.group_columns, self.target_column]


class IngestionConfig(_StrictModel):
    select_columns: bool = True
    aggregate_on_read: bool = True
    count_column: str = "registros"


class ValidationConfig(_StrictModel):
    min_rows: int = Field(default=100, ge=1)
    min_months: int = Field(default=24, ge=1)
    max_null_ratio: float = Field(default=0.05, ge=0, le=1)
    max_duplicate_ratio: float = Field(default=0.0, ge=0, le=1)
    allow_negative_target: bool = False
    fail_on_error: bool = True


class DataConfig(_StrictModel):
    source: Literal["local", "minio"] = "local"
    minio: MinioSourceConfig
    local: LocalSourceConfig = LocalSourceConfig()
    columns: ColumnsConfig
    ingestion: IngestionConfig = IngestionConfig()
    validation: ValidationConfig = ValidationConfig()


class OutliersConfig(_StrictModel):
    method: Literal["iqr", "none"] = "iqr"
    factor: float = Field(default=3.0, gt=0)


class PreprocessingConfig(_StrictModel):
    unknown_label: str = "DESCONOCIDO"
    strip_accents: bool = True
    drop_duplicates: bool = True
    fill_missing_months: bool = True
    drop_incomplete_last_month: bool = True
    incomplete_month_ratio: float = Field(default=0.6, gt=0, le=1)
    exclude_values: dict[str, list[str]] = Field(default_factory=dict)
    outliers: OutliersConfig = OutliersConfig()


class FeaturesConfig(_StrictModel):
    horizon: int = Field(default=1, ge=1)
    lags: list[int] = Field(default_factory=lambda: [1, 2, 3, 6, 12])
    rolling_windows: list[int] = Field(default_factory=lambda: [3, 6, 12])
    ewm_alpha: float = Field(default=0.3, gt=0, le=1)
    calendar_features: bool = True
    include_group_features: bool = True
    drop_warmup: bool = True

    @model_validator(mode="after")
    def _check_lags(self) -> FeaturesConfig:
        if any(lag < self.horizon for lag in self.lags):
            raise ValueError("Todos los lags deben ser >= horizon (si no, hay fuga de información)")
        # Los baselines naive y seasonal naive usan lag_{horizon} y lag_12.
        for required in (self.horizon, 12):
            if required not in self.lags:
                raise ValueError(f"features.lags debe incluir {required} (lo usan los baselines)")
        return self


class SplitConfig(_StrictModel):
    validation_months: int = Field(default=6, ge=1)
    test_months: int = Field(default=6, ge=1)
    cv_folds: int = Field(default=3, ge=2)


class ModelConfig(_StrictModel):
    algorithm: AlgorithmName = "xgboost"
    target_transform: Literal["none", "log1p"] = "none"
    early_stopping_rounds: int = Field(default=50, ge=1)
    refit_on_full_data: bool = True
    use_best_params: bool = True


class EvaluationConfig(_StrictModel):
    primary_metric: MetricName = "wape"
    promotion_tolerance: float = Field(default=0.0, ge=0)


class MlflowConfig(_StrictModel):
    enabled: bool = False
    required: bool = False
    experiment_name: str
    registered_model_name: str
    champion_alias: str = "champion"


class ArtifactsConfig(_StrictModel):
    upload_to_minio: bool = False
    bucket: str = "mlops-artifacts"
    prefix: str = "sis-mlops/"


class InferenceConfig(_StrictModel):
    default_horizon: int = Field(default=3, ge=1)
    max_horizon: int = Field(default=12, ge=1)
    exclude_values: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_horizons(self) -> InferenceConfig:
        if self.default_horizon > self.max_horizon:
            raise ValueError("inference.default_horizon no puede superar max_horizon")
        return self


class MonitoringConfig(_StrictModel):
    current_window_months: int = Field(default=6, ge=1)
    reference_window_months: int = Field(default=24, ge=1)
    psi_threshold: float = Field(default=0.2, gt=0)
    ks_pvalue_threshold: float = Field(default=0.05, gt=0, lt=1)
    drift_share_threshold: float = Field(default=0.3, gt=0, le=1)
    max_metric_degradation: float = Field(default=0.15, gt=0)


class ApiConfig(_StrictModel):
    title: str = "SIS MLOps API"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)


class AppConfig(_StrictModel):
    project: ProjectConfig
    paths: PathsConfig
    data: DataConfig
    preprocessing: PreprocessingConfig = PreprocessingConfig()
    features: FeaturesConfig = FeaturesConfig()
    split: SplitConfig = SplitConfig()
    model: ModelConfig = ModelConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    mlflow: MlflowConfig
    artifacts: ArtifactsConfig = ArtifactsConfig()
    inference: InferenceConfig = InferenceConfig()
    monitoring: MonitoringConfig = MonitoringConfig()
    api: ApiConfig = ApiConfig()


# =============================================================================
# hyperparameters.yaml
# =============================================================================


class SearchParam(_StrictModel):
    type: Literal["int", "float", "categorical"]
    low: float | None = None
    high: float | None = None
    log: bool = False
    choices: list[Any] | None = None

    @model_validator(mode="after")
    def _check_bounds(self) -> SearchParam:
        if self.type == "categorical":
            if not self.choices:
                raise ValueError("un parámetro categórico necesita 'choices'")
        elif self.low is None or self.high is None or self.low > self.high:
            raise ValueError("un parámetro numérico necesita low <= high")
        return self


class AlgorithmHyperparameters(_StrictModel):
    params: dict[str, Any] = Field(default_factory=dict)
    search_space: dict[str, SearchParam] = Field(default_factory=dict)


class OptimizationConfig(_StrictModel):
    n_trials: int = Field(default=30, ge=1)
    timeout_seconds: int | None = Field(default=1800, ge=1)


class HyperparametersConfig(_StrictModel):
    optimization: OptimizationConfig = OptimizationConfig()
    models: dict[AlgorithmName, AlgorithmHyperparameters]

    def for_algorithm(self, algorithm: str) -> AlgorithmHyperparameters:
        try:
            return self.models[algorithm]  # type: ignore[index]
        except KeyError as exc:
            raise ConfigurationError(
                f"No hay hiperparámetros para '{algorithm}' en hyperparameters.yaml"
            ) from exc


# =============================================================================
# Variables de entorno
# =============================================================================


class EnvSettings(BaseSettings):
    """Variables de entorno y `.env`. Los secretos se guardan como `SecretStr`."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    sis_env: Literal["development", "test", "staging", "production"] = "development"
    sis_data_source: Literal["local", "minio"] | None = None
    sis_mlflow_enabled: bool | None = None
    sis_project_root: Path | None = None
    sis_config_path: Path | None = None
    log_level: str = "INFO"

    minio_endpoint: str = "localhost:9000"
    minio_access_key: SecretStr | None = None
    minio_secret_key: SecretStr | None = None
    minio_secure: bool = False
    mlflow_bucket: str = "mlflow"
    mlflow_tracking_uri: str = "sqlite:///mlruns.db"

    api_key: SecretStr | None = None


# =============================================================================
# Carga
# =============================================================================


def find_project_root(start: Path | None = None) -> Path:
    """Busca hacia arriba la carpeta que contiene `config/config.yaml`."""
    env_root = os.environ.get("SIS_PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / DEFAULT_CONFIG_FILE).is_file():
            return candidate
    package_root = Path(__file__).resolve().parents[2]
    if (package_root / DEFAULT_CONFIG_FILE).is_file():
        return package_root
    raise ConfigurationError(
        "No se encontró config/config.yaml. Ejecute desde la raíz del proyecto o defina "
        "SIS_PROJECT_ROOT."
    )


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigurationError(f"No existe el archivo de configuración {path}")
    with path.open(encoding="utf-8") as handle:
        content = yaml.safe_load(handle) or {}
    if not isinstance(content, dict):
        raise ConfigurationError(f"{path} debe contener un mapa YAML")
    return content


def load_config(
    path: Path | None = None, root: Path | None = None, settings: EnvSettings | None = None
) -> AppConfig:
    """Carga y valida `config.yaml`, resuelve rutas y aplica overrides del entorno."""
    root = root or find_project_root()
    settings = settings or EnvSettings()
    path = path or settings.sis_config_path or root / DEFAULT_CONFIG_FILE
    if not path.is_absolute():
        path = root / path
    try:
        config = AppConfig(**_read_yaml(path))
    except ValidationError as exc:
        raise ConfigurationError(f"Configuración inválida en {path}:\n{exc}") from exc

    config.paths = config.paths.resolved(root)
    if settings.sis_data_source:
        config.data.source = settings.sis_data_source
    if settings.sis_mlflow_enabled is not None:
        config.mlflow.enabled = settings.sis_mlflow_enabled
    return config


def load_hyperparameters(
    path: Path | None = None, root: Path | None = None
) -> HyperparametersConfig:
    root = root or find_project_root()
    path = path or root / DEFAULT_HYPERPARAMETERS_FILE
    try:
        return HyperparametersConfig(**_read_yaml(path))
    except ValidationError as exc:
        raise ConfigurationError(f"Hiperparámetros inválidos en {path}:\n{exc}") from exc


@lru_cache(maxsize=1)
def get_settings() -> EnvSettings:
    root = find_project_root()
    return EnvSettings(_env_file=root / ".env")


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    return load_config(settings=get_settings())


@lru_cache(maxsize=1)
def get_hyperparameters() -> HyperparametersConfig:
    return load_hyperparameters()
