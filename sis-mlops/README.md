# sis-mlops

Pronóstico de las **atenciones mensuales del Seguro Integral de Salud (SIS, Perú)** por región
y nivel de establecimiento, con XGBoost, desde la capa Silver de un data lake en MinIO hasta
una API de predicción, con registro de modelos, orquestación y monitoreo.

| | |
|---|---|
| Tipo | Aprendizaje supervisado · regresión sobre series de tiempo (100 series: 25 regiones × 4 niveles) |
| Algoritmo | XGBoost Regressor global (intercambiable por Random Forest) |
| Métrica principal | WAPE = Σ\|y − ŷ\| / Σ\|y\| |
| Stack | Python 3.11+ · pandas · XGBoost · Optuna · MLflow · FastAPI · Typer · Pydantic |
| Infraestructura | Docker Compose · Caddy · Airflow · DVC · GitHub Actions / GitLab CI |
| API pública | https://sis-mlops.datathink.ing ([docs](https://sis-mlops.datathink.ing/docs)) |

Los datos de este repositorio son **sintéticos**: `python main.py seed` genera Parquet con el
mismo esquema y los mismos problemas de calidad que la capa Silver real (tildes
inconsistentes, columnas en texto, último mes incompleto). Con `SIS_DATA_SOURCE=minio` el mismo
código lee el bucket real.

---

## Contenido

1. [Arquitectura](#1-arquitectura)
2. [Estructura](#2-estructura)
3. [Datos](#3-datos)
4. [Instalación](#4-instalación)
5. [Comandos](#5-comandos)
6. [Metodología](#6-metodología)
7. [API](#7-api)
8. [Despliegue](#8-despliegue)
9. [Calidad](#9-calidad)
10. [Plan por fases](#10-plan-por-fases)

---

## 1. Arquitectura

Monolito modular (ADR-001 en [docs/PROMPT_Y_ARQUITECTURA.md](docs/PROMPT_Y_ARQUITECTURA.md)):
un paquete instalable con módulos separados por responsabilidad. MinIO, MLflow y Airflow son
servicios externos integrados, no componentes que se desarrollen.

```mermaid
flowchart LR
    subgraph MINIO["MinIO · data lake"]
        S["silver/sis/<br/>Parquet particionado"]
    end
    subgraph APP["sis-mlops (monolito modular)"]
        direction TB
        D["data/<br/>ingesta · validación · preprocesamiento · EDA"]
        F["features/<br/>variables sin fuga"]
        T["training/<br/>split temporal · Strategy · Optuna · métricas"]
        P["persistence/<br/>Joblib + UBJSON · champion/challenger"]
        I["inference/<br/>pronóstico recursivo"]
        M["monitoring/<br/>drift · degradación"]
        A["api/<br/>FastAPI"]
        D --> F --> T --> P --> I --> A
        P --> M
    end
    S -->|"proyección + pre-agregación"| D
    P -.-> MLF["MLflow Registry"]
    A --> U["Usuarios / sistemas"]
    AF["Airflow"] -.->|orquesta la CLI| APP
```

| Patrón | Dónde |
|---|---|
| Pipeline | `pipelines/steps.py`: `Pipeline`, `PipelineStep`, `IngestStep` … `MonitorStep` |
| Strategy + Factory | `training/trainer.py`: `XGBoostStrategy`, `RandomForestStrategy`, `ModelFactory` |
| Repository + Factory | `data/ingestion.py`: `DataRepository`, `LocalParquetRepository`, `MinioParquetRepository`, `build_repository` |
| Adapter | `data/minio_client.py` (`MinioStorage`), `persistence/model_registry.py` (`MLflowModelRegistry`) |
| Dependency Injection | `PipelineContext(config, hyperparameters, settings, state, options)` |
| Configuration | `settings.py`: YAML validado con Pydantic (`extra="forbid"`) + `.env` para secretos |
| Facade | `ModelRegistryService` (registro local + MLflow + MinIO), `ModelService` (API) |

## 2. Estructura

```
sis-mlops/
├── airflow/dags/sis_mlops_dags.py   DAGs: entrenamiento, monitoreo, inferencia batch
├── config/                          config.yaml (comportamiento) · hyperparameters.yaml
├── datasets/{source,raw,interim,processed}/
├── deploy/                          desplegar.sh · recibir-despliegue.sh · sis-mlops.caddy
├── docker/                          mlflow.Dockerfile · airflow.Dockerfile
├── docs/PROMPT_Y_ARQUITECTURA.md
├── notebooks/01_eda_silver_sis.ipynb
├── postman/sis-mlops.postman_collection.json
├── src/sis_mlops/
│   ├── settings.py · cli.py · exceptions.py · logging_config.py
│   ├── data/ · features/ · training/ · persistence/ · inference/
│   └── monitoring/ · pipelines/ · api/
├── tests/                           conftest · test_data · test_modeling · test_pipeline_e2e
├── check_deploy.sh                  verificación del servidor (solo lectura)
├── docker-compose.yml · docker-compose.vps.yml · Dockerfile · dvc.yaml
├── main.py                          punto de entrada único
└── pyproject.toml                   fuente de verdad de dependencias y herramientas
```

Artefactos por etapa:

```
datasets/raw/atenciones_raw.parquet           ← ingest
datasets/interim/atenciones_mensual.parquet   ← preprocess
datasets/processed/features.parquet + feature_engineer.joblib ← features
experiments/best_params.json · optuna_trials.csv              ← optimize
models/model.joblib · model.ubj · metadata.json · holdout_predictions.parquet ← train
models/registry/registry.json · v0001/ · v0002/ …             ← register
reports/<etapa>/<etapa>_report.json (+ PNG, CSV, MD)          ← cada etapa
logs/sis_mlops.log
```

## 3. Datos

Capa Silver: bucket `analitica-datos`, prefijo `silver/sis/anio=YYYY/semestre=S/*.parquet`
(los `_SUCCESS.json` se ignoran). En producción son ~755 archivos, ~75 M de filas (~900 MB,
2017–2025). Hay 21 columnas, **todas de tipo texto**:

`ano, mes, region, provincia, ubigeo_distrito, distrito, cod_unidad_ejecutora,
desc_unidad_ejecutora, cod_ipress, ipress, nivel_eess, plan_seguro, cod_servicio,
desc_servicio, sexo, grupo_edad, atenciones, _anio_origen, _semestre_origen, _archivo_origen,
_archivo_interno`

- Objetivo: `atenciones` (suma mensual). Granularidad: `region × nivel_eess`.
- No hay columna de fecha: el periodo se construye con `ano` + `mes`.
- Problemas conocidos: tildes inconsistentes (ÁNCASH / ANCASH), vacíos en provincia y
  distrito, `atenciones` no numéricas, último mes incompleto.

La ingesta lee **solo 5 columnas** de cada archivo y **pre-agrega por mes al leer**: los
~75 M de filas se convierten en ~12 mil antes de entrar a pandas.

## 4. Instalación

Requiere Python 3.11–3.13 (MLflow 2.x todavía no tiene ruedas de pyarrow para 3.14).

```bash
cd sis-mlops
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -e ".[dev]"         # + ".[notebooks]" para Jupyter, ".[dvc]" para DVC
cp .env.example .env
pre-commit install
```

## 5. Comandos

Todo pasa por una CLI única. Cada etapa se puede correr sola: lee de disco lo que dejó la
anterior y, si falta, dice qué ejecutar (`No existe … Ejecute primero: python main.py ingest`).

```bash
python main.py seed                      # datos sintéticos con el esquema Silver
python main.py ingest                    # MinIO o local → datasets/raw
python main.py validate                  # reglas de calidad → reports/validation
python main.py preprocess                # serie mensual limpia → datasets/interim
python main.py eda                       # reports/eda: JSON, Markdown y PNG
python main.py features                  # variables sin fuga → datasets/processed
python main.py optimize --n-trials 30    # Optuna → experiments/best_params.json
python main.py train                     # split temporal, early stopping, refit final
python main.py evaluate                  # métricas vs baselines, por grupo, gráficos
python main.py register                  # champion/challenger (local + MLflow)
python main.py models                    # versiones del registro
python main.py promote 2                 # promoción manual
python main.py predict --horizon 3 --region LIMA --nivel II
python main.py monitor --retrain         # drift + degradación → reentrena si hace falta
python main.py pipeline --eda --optimize # entrenamiento de punta a punta
python main.py serve                     # API en http://127.0.0.1:8000/docs
python main.py info                      # configuración efectiva y estado del modelo
```

DVC reproduce el pipeline sin repetir etapas cuyas dependencias no cambiaron:
`dvc repro` · `dvc metrics show`.

## 6. Metodología

| Práctica | Cómo |
|---|---|
| Sin fuga de información | La fila del mes *t* solo usa datos hasta *t − 1* (lags y ventanas sobre la serie desplazada) |
| Variables | lags 1, 2, 3, 6, 12 · medias y desvíos móviles 3, 6, 12 · EWM · media expansiva · momentum · variación interanual · mes cíclico · región y nivel como categóricas nativas |
| Partición temporal | train → validación (6 meses, early stopping) → test (6 meses). Nunca aleatoria |
| CV | Ventana expansiva (3 folds) para Optuna, sin tocar el test |
| Baselines | *Naive* (mes anterior) y *seasonal naive* (mismo mes del año anterior) |
| Reentrenamiento final | Con todo el histórico y el número de árboles que eligió el early stopping |
| Pronóstico multi-mes | Recursivo: cada predicción alimenta los lags del mes siguiente |
| Gobierno | Un challenger se promueve solo si mejora el WAPE del champion |
| Entrenar ≠ publicar | El nivel 0 se entrena (mejora al resto) pero no se publica (`inference.exclude_values`) |
| Monitoreo | PSI > 0,2 y KS p < 0,05 por variable; drift si > 30 % de variables; degradación si el WAPE empeora > 15 % |

### Resultados

Datos sintéticos (`python main.py seed`), test jun–nov 2025, 600 filas (100 series × 6 meses):

| Modelo | WAPE | MAE | R² |
|---|---:|---:|---:|
| Baseline naive | 7,10 % | | |
| Baseline seasonal naive | 10,73 % | | |
| **XGBoost (champion)** | **6,53 %** | 1 312 | 0,985 |
| XGBoost + `log1p` | 8,13 % | 1 634 | 0,975 |
| XGBoost + Optuna (30 trials) | 6,77 % | 1 360 | 0,982 |
| Random Forest | 6,16 % | 1 239 | 0,988 |

Con datos reales (proyecto de referencia, test jul–dic 2025): XGBoost WAPE **4,85 %** frente a
6,44 % del mejor baseline (~25 % menos error), R² 0,991. Detalle y experimentos descartados
en [docs/PROMPT_Y_ARQUITECTURA.md](docs/PROMPT_Y_ARQUITECTURA.md#6-resultados-y-experimentos).

## 7. API

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/health` | Estado y si hay modelo cargado |
| GET | `/model/info` | Algoritmo, fecha de corte, métricas de test, variables |
| POST | `/predict` | `{"horizon": 3, "region": ["LIMA"], "nivel_eess": ["I","II"]}` |
| POST | `/model/reload` | Recarga el champion. Exige `X-API-Key` si `API_KEY` está definida |

```bash
curl https://sis-mlops.datathink.ing/health
curl -X POST https://sis-mlops.datathink.ing/predict \
     -H "Content-Type: application/json" -d '{"horizon": 3, "region": ["CUSCO"]}'
```

Colección de Postman: [postman/sis-mlops.postman_collection.json](postman/sis-mlops.postman_collection.json).

## 8. Despliegue

### 8.1 Docker Compose

```bash
docker compose build
docker compose up -d api mlflow                 # API: 127.0.0.1:8010 · MLflow: 127.0.0.1:5000
docker compose run --rm trainer seed
docker compose run --rm trainer pipeline --eda
docker compose --profile airflow up -d airflow  # 127.0.0.1:8080
docker compose --profile local-minio up -d minio minio-init   # MinIO de desarrollo
```

Servicios: `api` (permanente), `trainer` (job, perfil `jobs`), `mlflow` (SQLite en volumen,
artefactos servidos por MLflow en un volumen o en MinIO), `airflow` (perfil `airflow`, zona
horaria America/Lima) y `minio` + `minio-init` (perfil `local-minio`). Todos los puertos se
publican solo en `127.0.0.1`.

### 8.2 VPS

```mermaid
flowchart TB
    subgraph HOST["VPS Contabo · Ubuntu 24.04"]
        CADDY["Caddy común (HTTPS)"]
        subgraph DOCKER["/opt/sis-mlops/repo/sis-mlops · Compose sis-mlops"]
            API["sis-mlops-api · 127.0.0.1:8010"]
            TR["sis-mlops-trainer (job)"]
            MLF["sis-mlops-mlflow · 127.0.0.1:5000"]
            AF["sis-mlops-airflow · 127.0.0.1:8080"]
        end
        VOL[("datasets · models · reports · experiments · logs")]
    end
    CADDY -->|"red edge-sis-mlops"| API
    API --- VOL
    TR --- VOL
    TR --> MLF
    AF -->|ejecuta la CLI| VOL
    U["Internet"] -->|sis-mlops.datathink.ing| CADDY
    DEV["PC"] -->|túnel SSH| MLF
    CI["GitHub Actions"] -->|"llave restringida: desplegar &lt;sha&gt;"| HOST
```

- Proyecto en `/opt/sis-mlops/repo` (clon del repositorio, con llave de despliegue de solo
  lectura); el receptor de CI está fuera del repo, en `/opt/sis-mlops/bin/`.
- La API se une a una red propia del proxy, `edge-sis-mlops`: ningún otro proyecto del
  servidor la alcanza. MLflow y Airflow no se publican: túnel SSH
  (`ssh -L 5000:127.0.0.1:5000 -L 8080:127.0.0.1:8080 contabo`).
- `.env` del servidor: `COMPOSE_FILE=docker-compose.yml:docker-compose.vps.yml`,
  `APP_UID=1001` (dueño de las carpetas montadas), `API_KEY`, `SIS_DATA_SOURCE`.
- Antes del primer entrenamiento: `bash check_deploy.sh` (solo lee).
- Despliegue manual: `bash deploy/desplegar.sh [entrenar] [optimizar]`.

### 8.3 CI/CD

**GitHub Actions** ([.github/workflows/sis-mlops-deploy.yml](../.github/workflows/sis-mlops-deploy.yml)):
`push` a `main` en `sis-mlops/**` → `ruff check` → `ruff format --check` → `mypy` →
`pytest --cov` → despliegue por SSH → verificación por HTTPS. `workflow_dispatch` permite
reentrenar (`entrenar`) y optimizar (`optimizar`). La llave de CI solo puede ejecutar
`recibir-despliegue.sh`, que acepta `desplegar <sha> [entrenar] [optimizar]`, comprueba que
el commit esté en `main` y despliega con un candado (nunca dos a la vez).

Secrets del entorno `production`: `VPS_HOST`, `VPS_USER`, `VPS_PORT`, `VPS_SSH_KEY`,
`VPS_KNOWN_HOSTS`.

**GitLab CI** ([.gitlab-ci.yml](.gitlab-ci.yml)): `lint → test → build (Container Registry) →
deploy (manual, SSH)`, con reportes JUnit y Cobertura.

**Airflow**: `sis_mlops_training` (día 5 de cada mes, 03:00), `sis_mlops_monitoring` (lunes,
reentrena si hace falta) y `sis_mlops_batch_inference` (día 6). Los DAGs solo llaman a la CLI.

## 9. Calidad

```bash
ruff check . && ruff format --check . && mypy && pytest --cov
```

- 34 pruebas: unitarias (ingesta, validación, preprocesamiento, variables sin fuga,
  partición, métricas, estrategias, registro, configuración) y de extremo a extremo
  (pipeline completo, pronóstico, monitoreo y API), con configuración aislada en `tmp_path`.
- Identificadores en inglés; docstrings, logs, mensajes, reportes y documentación en español.

## 10. Plan por fases

| Fase | Entregable | Estado |
|---|---|---|
| 1 | Estructura, configuración tipada, CLI, logging | ✔ |
| 2 | Ingesta escalable, validación, preprocesamiento, EDA, datos sintéticos | ✔ |
| 3 | Variables, entrenamiento, Optuna, evaluación, persistencia, registro | ✔ |
| 4 | Inferencia, API, monitoreo | ✔ |
| 5 | Pruebas, notebook de EDA | ✔ |
| 6 | Docker, Compose, MLflow, Airflow, DVC, CI/CD, despliegue | ✔ |
| 7 | Conectar la capa Silver real (MinIO) y reentrenar | pendiente: credenciales del bucket |
