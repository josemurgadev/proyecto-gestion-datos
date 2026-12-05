"""Generador de datos sintéticos con el mismo esquema que la capa Silver del SIS.

Permite desarrollar, probar y correr la CI sin acceso a MinIO. Reproduce también los
problemas de calidad conocidos de la fuente real:

- todas las columnas son texto (incluida `atenciones`);
- tildes inconsistentes en la región (ÁNCASH / ANCASH);
- vacíos en provincia y distrito;
- valores no numéricos en `atenciones`;
- el último mes llega incompleto;
- archivos `_SUCCESS.json` junto a los Parquet.

Estructura: `anio=YYYY/semestre=S/atenciones_sis_YYYY_sS/part-NNN-NNNNN.parquet`.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sis_mlops.logging_config import get_logger

logger = get_logger(__name__)

SILVER_COLUMNS = [
    "ano",
    "mes",
    "region",
    "provincia",
    "ubigeo_distrito",
    "distrito",
    "cod_unidad_ejecutora",
    "desc_unidad_ejecutora",
    "cod_ipress",
    "ipress",
    "nivel_eess",
    "plan_seguro",
    "cod_servicio",
    "desc_servicio",
    "sexo",
    "grupo_edad",
    "atenciones",
    "_anio_origen",
    "_semestre_origen",
    "_archivo_origen",
    "_archivo_interno",
]

# Región → (escala relativa, código de ubigeo de departamento)
REGIONS: dict[str, tuple[float, str]] = {
    "AMAZONAS": (0.35, "01"),
    "ÁNCASH": (0.75, "02"),
    "APURÍMAC": (0.40, "03"),
    "AREQUIPA": (0.80, "04"),
    "AYACUCHO": (0.55, "05"),
    "CAJAMARCA": (1.00, "06"),
    "CALLAO": (0.55, "07"),
    "CUSCO": (0.90, "08"),
    "HUANCAVELICA": (0.40, "09"),
    "HUÁNUCO": (0.60, "10"),
    "ICA": (0.50, "11"),
    "JUNÍN": (0.85, "12"),
    "LA LIBERTAD": (1.10, "13"),
    "LAMBAYEQUE": (0.80, "14"),
    "LIMA": (3.50, "15"),
    "LORETO": (0.75, "16"),
    "MADRE DE DIOS": (0.15, "17"),
    "MOQUEGUA": (0.15, "18"),
    "PASCO": (0.25, "19"),
    "PIURA": (1.20, "20"),
    "PUNO": (0.95, "21"),
    "SAN MARTÍN": (0.70, "22"),
    "TACNA": (0.25, "23"),
    "TUMBES": (0.20, "24"),
    "UCAYALI": (0.45, "25"),
}

# Nivel del establecimiento → atenciones mensuales base de una región de escala 1.
LEVELS: dict[str, float] = {"0": 150.0, "I": 60_000.0, "II": 18_000.0, "III": 12_000.0}

PLANS = ["SIS GRATUITO", "SIS PARA TODOS", "SIS INDEPENDIENTE", "SIS EMPRENDEDOR"]
SERVICES = [
    ("001", "CONSULTA EXTERNA"),
    ("002", "EMERGENCIA"),
    ("003", "HOSPITALIZACIÓN"),
    ("004", "ODONTOLOGÍA"),
    ("005", "CONTROL PRENATAL"),
]
AGE_GROUPS = ["00-04", "05-11", "12-17", "18-29", "30-59", "60+"]


@dataclass
class SyntheticReport:
    """Resumen de los datos generados."""

    output_dir: str
    start: str
    end: str
    regions: int
    files: int
    rows: int
    generated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def _seasonality(month: int) -> float:
    # Más atenciones en marzo–julio (temporada de friaje e IRAs), menos en enero y diciembre.
    return 1.0 + 0.12 * np.sin(2 * np.pi * (month - 2) / 12) - 0.05 * (month in (1, 12))


def _shock(year: int, month: int) -> float:
    # Caída por la pandemia (abr–jun 2020) y recuperación gradual.
    if year == 2020 and 4 <= month <= 6:
        return 0.45
    if year == 2020 and month >= 7:
        return 0.65 + 0.05 * (month - 7)
    if year == 2021 and month <= 6:
        return 0.85 + 0.02 * month
    return 1.0


def _series_frame(
    rng: np.random.Generator, periods: pd.DatetimeIndex, rows_per_series: int, regions: list[str]
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for region in regions:
        scale, dept = REGIONS[region]
        for level, base in LEVELS.items():
            trend = rng.uniform(0.01, 0.05)  # crecimiento anual de la serie
            level_noise = 0.25 if level == "0" else 0.03
            # Desvío persistente AR(1): campañas, cierres o aperturas de establecimientos
            # que duran varios meses. Es lo que hace útiles a los lags cortos frente al
            # seasonal naive, como en los datos reales.
            persistent, phi, sigma = 0.0, 0.8, 0.05
            for step, period in enumerate(periods):
                persistent = phi * persistent + rng.normal(0, sigma)
                value = (
                    base
                    * scale
                    * (1 + trend) ** (step / 12)
                    * _seasonality(period.month)
                    * _shock(period.year, period.month)
                    * np.exp(persistent)
                    * rng.lognormal(0, level_noise)
                )
                shares = rng.dirichlet(np.ones(rows_per_series))
                for share in shares:
                    records.append(
                        {
                            "period": period,
                            "region": region,
                            "dept": dept,
                            "nivel_eess": level,
                            "atenciones": max(round(value * share), 0),
                        }
                    )
    return pd.DataFrame.from_records(records)


def _to_silver(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n = len(frame)
    province_idx = rng.integers(1, 8, n)
    district_idx = rng.integers(1, 15, n)
    ipress_idx = rng.integers(1, 400, n)
    service_idx = rng.integers(0, len(SERVICES), n)

    region = frame["region"].astype(str)
    no_accent = rng.random(n) < 0.3  # ~30 % de filas sin tilde: ÁNCASH / ANCASH
    region = region.where(~no_accent, region.map(_strip_accents))

    silver = pd.DataFrame(
        {
            "ano": frame["period"].dt.year.astype(str),
            "mes": frame["period"].dt.month.map("{:02d}".format),
            "region": region,
            "provincia": [f"PROVINCIA {i:02d}" for i in province_idx],
            "ubigeo_distrito": [
                f"{d}{p:02d}{q:02d}"
                for d, p, q in zip(frame["dept"], province_idx, district_idx, strict=True)
            ],
            "distrito": [f"DISTRITO {i:02d}" for i in district_idx],
            "cod_unidad_ejecutora": [f"{int(d) * 10:04d}" for d in frame["dept"]],
            "desc_unidad_ejecutora": "GOBIERNO REGIONAL " + frame["region"].astype(str),
            "cod_ipress": [f"{i:08d}" for i in ipress_idx],
            "ipress": [f"ESTABLECIMIENTO {i:04d}" for i in ipress_idx],
            "nivel_eess": frame["nivel_eess"].astype(str),
            "plan_seguro": rng.choice(PLANS, n),
            "cod_servicio": [SERVICES[i][0] for i in service_idx],
            "desc_servicio": [SERVICES[i][1] for i in service_idx],
            "sexo": rng.choice(["F", "M"], n, p=[0.58, 0.42]),
            "grupo_edad": rng.choice(AGE_GROUPS, n),
            "atenciones": frame["atenciones"].astype(int).astype(str),
        }
    )
    # Vacíos en provincia/distrito (~2 %) y valores no numéricos en atenciones (~0,1 %).
    empty = rng.random(n) < 0.02
    silver.loc[empty, ["provincia", "distrito"]] = ""
    invalid = rng.random(n) < 0.001
    silver.loc[invalid, "atenciones"] = rng.choice(["", "N/A", "s/d"], int(invalid.sum()))
    return silver


def generate_silver_dataset(
    output_dir: Path,
    start: str = "2017-01",
    end: str = "2025-12",
    n_regions: int | None = None,
    rows_per_series: int = 4,
    rows_per_file: int = 25_000,
    incomplete_last_month_ratio: float = 0.35,
    seed: int = 42,
) -> SyntheticReport:
    """Genera Parquet particionados con el esquema Silver (todas las columnas `str`)."""
    rng = np.random.default_rng(seed)
    periods = pd.date_range(start=f"{start}-01", end=f"{end}-01", freq="MS")
    regions = list(REGIONS)[: n_regions or len(REGIONS)]

    frame = _series_frame(rng, periods, rows_per_series, regions)
    last = frame["period"] == periods[-1]
    frame.loc[last, "atenciones"] = (
        frame.loc[last, "atenciones"] * incomplete_last_month_ratio
    ).round()
    silver = _to_silver(frame, rng)

    output_dir.mkdir(parents=True, exist_ok=True)
    files = 0
    semester = np.where(frame["period"].dt.month <= 6, 1, 2)
    for (year, sem), chunk in silver.groupby([silver["ano"], semester], sort=True):
        name = f"atenciones_sis_{year}_s{sem}"
        folder = output_dir / f"anio={year}" / f"semestre={sem}" / name
        folder.mkdir(parents=True, exist_ok=True)
        rows = chunk.reset_index(drop=True)
        for part, begin in enumerate(range(0, len(rows), rows_per_file), start=1):
            piece = rows.iloc[begin : begin + rows_per_file].copy()
            file_name = f"part-{part:03d}-{begin + 1:05d}.parquet"
            piece["_anio_origen"] = str(year)
            piece["_semestre_origen"] = str(sem)
            piece["_archivo_origen"] = f"{name}.zip"
            piece["_archivo_interno"] = f"{name}_{part:03d}.csv"
            piece[SILVER_COLUMNS].astype(str).to_parquet(folder / file_name, index=False)
            files += 1
        (folder / "_SUCCESS.json").write_text(
            json.dumps({"rows": len(rows), "status": "ok"}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    report = SyntheticReport(
        output_dir=str(output_dir),
        start=start,
        end=end,
        regions=len(regions),
        files=files,
        rows=len(silver),
    )
    logger.info(
        "Datos sintéticos generados en %s: %d archivos, %d filas (%s a %s)",
        output_dir,
        files,
        len(silver),
        start,
        end,
    )
    return report
