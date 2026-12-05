"""Ingesta escalable de la capa Silver (patrones Repository y Factory).

La fuente real tiene ~75 M filas en 755 Parquet: no se puede cargar entera en pandas.
Por eso cada archivo se lee con **proyección** (solo año, mes, grupos y objetivo) y se
**pre-agrega por mes** antes de concatenar; al final se vuelve a agregar entre archivos.
El resultado son unas decenas de miles de filas.

La fuente (MinIO o disco local) queda detrás del contrato `DataRepository`.
"""

from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import pandas as pd

from sis_mlops.data.minio_client import MinioStorage
from sis_mlops.exceptions import DataSourceError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, EnvSettings

logger = get_logger(__name__)


# =============================================================================
# Repository
# =============================================================================


class DataRepository(Protocol):
    """Contrato de una fuente de Parquet."""

    description: str

    def list_files(self) -> list[str]: ...

    def read_parquet(self, name: str, columns: list[str] | None) -> pd.DataFrame: ...


class LocalParquetRepository:
    """Parquet en disco local (desarrollo, pruebas y CI)."""

    def __init__(self, root: Path, pattern: str = "**/*.parquet") -> None:
        self.root = root
        self.pattern = pattern
        self.description = f"local:{root}"

    def list_files(self) -> list[str]:
        if not self.root.is_dir():
            raise DataSourceError(
                f"No existe la carpeta de datos {self.root}. Ejecute primero: python main.py seed"
            )
        return sorted(
            p.relative_to(self.root).as_posix()
            for p in self.root.glob(self.pattern)
            if p.is_file() and p.suffix == ".parquet"
        )

    def read_parquet(self, name: str, columns: list[str] | None) -> pd.DataFrame:
        try:
            return pd.read_parquet(self.root / name, columns=columns)
        except Exception as exc:
            raise DataSourceError(f"No se pudo leer {self.root / name}: {exc}") from exc


class MinioParquetRepository:
    """Parquet en MinIO (capa Silver del data lake)."""

    def __init__(self, storage: MinioStorage, bucket: str, prefix: str) -> None:
        self.storage = storage
        self.bucket = bucket
        self.prefix = prefix
        self.description = f"minio:s3://{bucket}/{prefix}"

    def list_files(self) -> list[str]:
        return self.storage.list_objects(self.bucket, self.prefix, suffix=".parquet")

    def read_parquet(self, name: str, columns: list[str] | None) -> pd.DataFrame:
        data = self.storage.read_bytes(self.bucket, name)
        try:
            return pd.read_parquet(io.BytesIO(data), columns=columns)
        except Exception as exc:
            raise DataSourceError(f"No se pudo leer s3://{self.bucket}/{name}: {exc}") from exc


def build_repository(config: AppConfig, settings: EnvSettings) -> DataRepository:
    """Factory: crea el repositorio según `data.source`."""
    if config.data.source == "minio":
        storage = MinioStorage(settings)
        return MinioParquetRepository(storage, config.data.minio.bucket, config.data.minio.prefix)
    return LocalParquetRepository(config.paths.source, config.data.local.pattern)


# =============================================================================
# Ingestor
# =============================================================================


@dataclass
class IngestionReport:
    source: str
    files: int = 0
    rows_read: int = 0
    rows_output: int = 0
    invalid_target_rows: int = 0
    negative_target_rows: int = 0
    columns: list[str] = field(default_factory=list)
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    finished_at: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )


class DataIngestor:
    """Lee la fuente con proyección de columnas y pre-agregación mensual por archivo."""

    def __init__(self, repository: DataRepository, config: AppConfig) -> None:
        self.repository = repository
        self.config = config
        cols = config.data.columns
        self.keys = [cols.year_column, cols.month_column, *cols.group_columns]
        self.target = cols.target_column
        self.count_column = config.data.ingestion.count_column

    def run(self) -> tuple[pd.DataFrame, IngestionReport]:
        report = IngestionReport(source=self.repository.description)
        files = self.repository.list_files()
        if not files:
            raise DataSourceError(f"No hay archivos Parquet en {self.repository.description}")
        logger.info("Ingesta desde %s: %d archivos", self.repository.description, len(files))

        ingestion = self.config.data.ingestion
        columns = [*self.keys, self.target] if ingestion.select_columns else None
        parts: list[pd.DataFrame] = []
        for index, name in enumerate(files, start=1):
            frame = self._read(name, columns, report)
            parts.append(self._aggregate(frame) if ingestion.aggregate_on_read else frame)
            if index % 50 == 0 or index == len(files):
                logger.info(
                    "  %d/%d archivos leídos (%d filas)", index, len(files), report.rows_read
                )

        data = pd.concat(parts, ignore_index=True)
        if ingestion.aggregate_on_read:
            # Un mismo grupo aparece en varios archivos: se vuelve a agregar.
            data = self._aggregate(data, already_aggregated=True)

        report.files = len(files)
        report.rows_output = len(data)
        report.columns = list(data.columns)
        report.finished_at = datetime.now(UTC).isoformat()
        logger.info("Ingesta terminada: %d filas leídas → %d filas", report.rows_read, len(data))
        return data, report

    def _read(self, name: str, columns: list[str] | None, report: IngestionReport) -> pd.DataFrame:
        try:
            frame = self.repository.read_parquet(name, columns)
        except DataSourceError:
            raise
        except Exception as exc:
            raise DataSourceError(f"Error leyendo {name}: {exc}") from exc
        missing = [c for c in [*self.keys, self.target] if c not in frame.columns]
        if missing:
            raise DataSourceError(f"{name} no tiene las columnas {missing}")

        report.rows_read += len(frame)
        # En Silver todo es texto: se convierte el objetivo y se cuentan los inválidos.
        target = pd.to_numeric(frame[self.target], errors="coerce")
        invalid = target.isna()
        report.invalid_target_rows += int(invalid.sum())
        report.negative_target_rows += int((target < 0).sum())
        frame = frame.loc[~invalid].copy()
        frame[self.target] = target[~invalid]
        for key in self.keys:
            frame[key] = frame[key].fillna("").astype(str)
        return frame

    def _aggregate(self, frame: pd.DataFrame, already_aggregated: bool = False) -> pd.DataFrame:
        count = (self.count_column, "sum") if already_aggregated else (self.target, "size")
        return frame.groupby(self.keys, as_index=False, sort=True, dropna=False).agg(
            **{self.target: (self.target, "sum"), self.count_column: count}
        )
