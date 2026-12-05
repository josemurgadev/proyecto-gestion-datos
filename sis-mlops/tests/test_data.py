"""Pruebas de ingesta, validación y preprocesamiento."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sis_mlops.data import PERIOD_COLUMN
from sis_mlops.data.ingestion import DataIngestor, LocalParquetRepository
from sis_mlops.data.preprocessing import Preprocessor, normalize_text
from sis_mlops.data.synthetic import SILVER_COLUMNS
from sis_mlops.data.validation import DataValidator
from sis_mlops.exceptions import DataSourceError, DataValidationError
from sis_mlops.settings import AppConfig


def _ingest(config: AppConfig) -> tuple[pd.DataFrame, object]:
    repository = LocalParquetRepository(config.paths.source, config.data.local.pattern)
    return DataIngestor(repository, config).run()


def test_synthetic_data_matches_silver_schema(seeded_config: AppConfig) -> None:
    files = sorted(seeded_config.paths.source.rglob("*.parquet"))
    assert files, "el generador no escribió Parquet"
    assert list(seeded_config.paths.source.rglob("_SUCCESS.json"))
    sample = pd.read_parquet(files[0])
    assert list(sample.columns) == SILVER_COLUMNS
    assert all(
        dtype is np.dtype(object) for dtype in sample.dtypes
    )  # todo es texto, como en Silver


def test_repository_ignores_non_parquet_files(seeded_config: AppConfig) -> None:
    repository = LocalParquetRepository(seeded_config.paths.source)
    assert all(name.endswith(".parquet") for name in repository.list_files())


def test_repository_without_data_suggests_seed(config: AppConfig) -> None:
    with pytest.raises(DataSourceError, match="seed"):
        LocalParquetRepository(config.paths.source).list_files()


def test_ingestion_aggregates_without_losing_volume(seeded_config: AppConfig) -> None:
    data, report = _ingest(seeded_config)
    source = pd.concat(pd.read_parquet(p) for p in seeded_config.paths.source.rglob("*.parquet"))
    expected = pd.to_numeric(source["atenciones"], errors="coerce").sum()

    assert report.rows_read == len(source)
    assert len(data) < report.rows_read  # pre-agregación mensual
    assert data["atenciones"].sum() == pytest.approx(expected)
    assert set(data.columns) == {"ano", "mes", "region", "nivel_eess", "atenciones", "registros"}
    assert not data.duplicated(["ano", "mes", "region", "nivel_eess"]).any()


def test_validation_passes_on_clean_data(seeded_config: AppConfig) -> None:
    data, _ = _ingest(seeded_config)
    report = DataValidator(seeded_config).validate(data)
    assert report.passed
    assert report.summary["months"] == 60


def test_validation_fails_on_negative_target(seeded_config: AppConfig) -> None:
    data, _ = _ingest(seeded_config)
    data.loc[data.index[:5], "atenciones"] = -10
    with pytest.raises(DataValidationError) as error:
        DataValidator(seeded_config).validate(data)
    assert "objetivo_numerico_no_negativo" in str(error.value)


def test_validation_reports_missing_columns(seeded_config: AppConfig) -> None:
    data, _ = _ingest(seeded_config)
    report = DataValidator(seeded_config).validate(
        data.drop(columns="region"), raise_on_error=False
    )
    assert not report.passed
    assert report.errors[0].name == "columnas_requeridas"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (" Áncash ", "ANCASH"),
        ("san  martín", "SAN MARTIN"),
        ("", "DESCONOCIDO"),
        (None, "DESCONOCIDO"),
    ],
)
def test_normalize_text(value: object, expected: str) -> None:
    assert normalize_text(value) == expected


def test_preprocessing_unifies_accents_and_drops_incomplete_month(seeded_config: AppConfig) -> None:
    data, _ = _ingest(seeded_config)
    monthly, report = Preprocessor(seeded_config).run(data)

    assert monthly.groupby(["region", "nivel_eess"]).ngroups == 16  # 4 regiones × 4 niveles
    assert report.normalized_values["region"] > 0  # ÁNCASH y ANCASH se unificaron
    assert report.dropped_last_month == "2023-12-01"
    assert monthly[PERIOD_COLUMN].max() == pd.Timestamp("2023-11-01")
    assert (monthly["atenciones"] >= 0).all()


def test_preprocessing_fills_missing_months_with_zero(config: AppConfig) -> None:
    config.preprocessing.drop_incomplete_last_month = False
    config.preprocessing.outliers.method = "none"
    raw = pd.DataFrame(
        {
            "ano": ["2024", "2024", "2024"],
            "mes": ["01", "03", "03"],
            "region": ["LIMA", "LIMA", "Lima"],
            "nivel_eess": ["I", "I", "I"],
            "atenciones": [10.0, 5.0, 7.0],
        }
    )
    monthly, report = Preprocessor(config).run(raw)
    assert monthly["atenciones"].tolist() == [10.0, 0.0, 12.0]
    assert report.filled_months == 1


def test_preprocessing_keeps_equal_counts_of_accent_variants(config: AppConfig) -> None:
    config.preprocessing.drop_incomplete_last_month = False
    config.preprocessing.outliers.method = "none"
    raw = pd.DataFrame(
        {
            "ano": ["2024", "2024"],
            "mes": ["01", "01"],
            "region": ["ÁNCASH", "ANCASH"],
            "nivel_eess": ["I", "I"],
            "atenciones": [10.0, 10.0],
        }
    )
    monthly, _ = Preprocessor(config).run(raw)
    assert monthly["atenciones"].tolist() == [20.0]
