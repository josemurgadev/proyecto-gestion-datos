# Plantilla para nuevos proyectos MLOps (extraída de `sis-mlops`)

Este documento reúne todo lo que se usó para construir `sis-mlops`: el prompt, la
arquitectura, los patrones, las nomenclaturas, los estándares de código, la infraestructura
y las lecciones aprendidas. Sirve para generar un proyecto nuevo con la misma calidad.

| | |
|---|---|
| Proyecto de referencia | `sis-mlops` (repo `carangop/sum`, subcarpeta `sis-mlops/`) |
| Dominio | Pronóstico de atenciones mensuales del SIS (Perú) |
| Tipo | Aprendizaje supervisado · regresión sobre series de tiempo |
| Algoritmo | XGBoost Regressor (intercambiable por Random Forest) |
| Stack | Python 3.11+ · pandas · XGBoost · Optuna · MLflow · FastAPI · Typer · Pydantic |
| Datos | MinIO (data lake bronze/silver/gold) · Parquet particionado |
| Infraestructura | Docker Compose · VPS Contabo Ubuntu 24.04 · Airflow · DVC · GitHub Actions / GitLab CI |

**Cómo usarlo**

1. Copia el **prompt maestro** (sección 1) y reemplaza los `{{MARCADORES}}`.
2. Pégale al asistente también las secciones 3 a 9 como estándares obligatorios.
3. Revisa el resultado con el **checklist** (sección 11).

---

## Índice

1. [Prompt maestro (parametrizable)](#1-prompt-maestro-parametrizable)
2. [Prompt original de sis-mlops](#2-prompt-original-de-sis-mlops)
3. [Arquitectura](#3-arquitectura)
4. [Estructura de carpetas](#4-estructura-de-carpetas)
5. [Nomenclaturas](#5-nomenclaturas)
6. [Estándares de código Python](#6-estándares-de-código-python)
7. [Buenas prácticas de Machine Learning](#7-buenas-prácticas-de-machine-learning)
8. [Configuración: YAML y .env](#8-configuración-yaml-y-env)
9. [Infraestructura, CI/CD y despliegue](#9-infraestructura-cicd-y-despliegue)
10. [Git y commits](#10-git-y-commits)
11. [Checklist del nuevo proyecto](#11-checklist-del-nuevo-proyecto)
12. [Lecciones aprendidas](#12-lecciones-aprendidas)

---

## 1. Prompt maestro (parametrizable)

Reemplaza cada `{{MARCADOR}}`. Los valores de ejemplo corresponden a `sis-mlops`.

| Marcador | Significado | Ejemplo en sis-mlops |
|---|---|---|
| `{{PROYECTO}}` | Nombre del proyecto (kebab-case) | `sis-mlops` |
| `{{PAQUETE}}` | Paquete Python (snake_case) | `sis_mlops` |
| `{{PREFIJO_ENV}}` | Prefijo de variables de entorno | `SIS_` |
| `{{DOMINIO}}` | Qué se predice y para quién | atenciones mensuales del SIS (Perú) |
| `{{TIPO_PROBLEMA}}` | Regresión, clasificación, series de tiempo… | regresión sobre series de tiempo |
| `{{ALGORITMO}}` | Algoritmo principal | XGBoost Regressor |
| `{{ALGORITMO_ALT}}` | Algoritmo alternativo (Strategy) | Random Forest |
| `{{BUCKET}}` / `{{PREFIJO}}` | Ubicación de los datos en MinIO | `analitica-datos` / `silver/sis/` |
| `{{ESQUEMA}}` | Columnas y tipos de la fuente | 21 columnas `str` (ano, mes, region…) |
| `{{OBJETIVO}}` | Variable objetivo | `atenciones` |
| `{{GRANULARIDAD}}` | Columnas que definen cada serie o entidad | `region × nivel_eess` |
| `{{METRICA}}` | Métrica principal | WAPE |
| `{{SERVIDOR}}` | Servidor de despliegue | Contabo Ubuntu 24.04, `/u01/{{PROYECTO}}` |

````markdown
# Rol
Actúa como ingeniero de MLOps senior. Construye un proyecto Python completo, listo para
producción, aplicando las mejores prácticas de arquitectura, desarrollo y MLOps.
Trabaja por fases, verifica cada una y no entregues nada que no hayas ejecutado.

# Objetivo
Proyecto `{{PROYECTO}}` (paquete `{{PAQUETE}}`): {{DOMINIO}} con aprendizaje supervisado
({{TIPO_PROBLEMA}}) usando {{ALGORITMO}}, desde la capa Silver de un data lake en MinIO hasta
una API de predicción, con orquestación, registro de modelos y monitoreo.

# Datos
- Fuente: MinIO, bucket `{{BUCKET}}`, prefijo `{{PREFIJO}}` (Parquet particionado
  `anio=YYYY/...`). Ignorar archivos que no sean `*.parquet` (p. ej. `_SUCCESS.json`).
- Esquema: {{ESQUEMA}}.
- Objetivo: `{{OBJETIVO}}`. Granularidad: {{GRANULARIDAD}}.
- Describe el volumen (archivos, filas, tamaño) y diseña la ingesta para que NO cargue
  todo en memoria: proyección de columnas y pre-agregación por archivo.
- Señala problemas de calidad conocidos (tildes, vacíos, tipos en texto, meses incompletos).

# Requisitos funcionales
1. Ingesta escalable con fuente intercambiable (MinIO / disco local) tras un mismo contrato.
2. Validación de calidad con reporte JSON (columnas requeridas, nulos, tipos, rangos,
   duplicados, cobertura y continuidad temporal). Falla si no se cumplen las reglas.
3. EDA reproducible: resumen JSON, reporte Markdown y gráficos PNG.
4. Preprocesamiento: normalizar texto, descartar inválidos (y reportarlos), completar
   huecos, detectar periodos incompletos y tratar outliers (IQR configurable).
5. Feature engineering sin fuga de información (lags, ventanas móviles, EWM, calendario
   cíclico, categóricas nativas). El transformador se persiste con el modelo.
6. Entrenamiento con partición temporal train/validación/test (nunca aleatoria),
   early stopping y reentrenamiento final con todo el histórico.
7. Optimización de hiperparámetros con Optuna (TPE + pruning) y validación cruzada
   de ventana expansiva.
8. Evaluación con varias métricas ({{METRICA}} como principal) comparada contra baselines
   simples; métricas por grupo y gráficos.
9. Persistencia: Joblib (bundle completo: modelo + features + metadatos) y formato nativo
   del algoritmo.
10. Registro champion/challenger local + MLflow: promover solo si mejora {{METRICA}}.
    Comandos para listar versiones y promover manualmente.
11. Inferencia (multi-paso si es serie de tiempo) y API FastAPI: /health, /model/info,
    /predict, /model/reload, con API key opcional para endpoints de escritura.
12. Monitoreo: drift (PSI + Kolmogorov-Smirnov) y degradación de la métrica →
    reentrenamiento condicional.
13. Generador de datos sintéticos con el mismo esquema de la fuente para desarrollar y
    probar sin acceso a MinIO.

# Arquitectura y estándares
- Monolito modular con src layout, paquete instalable:
  data/, features/, training/, persistence/, inference/, monitoring/, pipelines/, api/.
- Patrones: Pipeline, Strategy ({{ALGORITMO}} / {{ALGORITMO_ALT}}), Factory, Repository,
  Adapter (MinIO, MLflow), Dependency Injection (contexto del pipeline), Configuration.
- Configuración tipada con Pydantic: comportamiento en YAML versionado
  (`config/config.yaml`, `config/hyperparameters.yaml`); secretos solo en `.env`.
- CLI única con Typer: `python main.py <comando>`; cada etapa se puede ejecutar sola o
  encadenada, leyendo de disco lo que produjo la etapa anterior.
- Type hints completos, ruff, mypy, pytest (unitarias + extremo a extremo), pre-commit.
- Logging centralizado (consola + archivo rotativo) y jerarquía de excepciones de dominio.
- Código (identificadores) en inglés; docstrings, comentarios, logs, mensajes, reportes y
  documentación en español.

# Infraestructura
- Dockerfile multi-stage, usuario no root (UID 1000), HEALTHCHECK.
- docker-compose para un único servidor donde MinIO ya corre como servicio del host:
  conectar por `host.docker.internal` (host-gateway). Servicios: api, trainer (job),
  mlflow (artefactos en MinIO) y airflow (perfil). Puertos solo en 127.0.0.1.
- DVC para el pipeline reproducible; CI/CD: lint → test → build → deploy por SSH.
- DAGs de Airflow: entrenamiento periódico, monitoreo, inferencia batch.
- Servidor: {{SERVIDOR}}. Verifica puertos ocupados antes de asignar los propios.

# Entregables
Código completo, pruebas que pasen, README (arquitectura, comandos, metodología,
despliegue) y `docs/PROMPT_Y_ARQUITECTURA.md` (algoritmo, decisiones, resultados reales,
experimentos descartados). Verifica todo de extremo a extremo antes de entregar.
````

---

## 2. Prompt original de sis-mlops

Prompt con el que se construyó el proyecto (también en
`sis-mlops/docs/PROMPT_Y_ARQUITECTURA.md`, sección 3).

````markdown
# Rol
Actúa como ingeniero de MLOps senior. Construye un proyecto Python completo, listo para
producción, aplicando las mejores prácticas de arquitectura y desarrollo.

# Objetivo
Proyecto `sis-mlops`: pronosticar las atenciones mensuales del Seguro Integral de Salud
(SIS, Perú) con aprendizaje supervisado (XGBoost Regressor), desde la capa Silver de un
data lake en MinIO hasta una API de predicción, con orquestación y monitoreo.

# Datos (capa Silver, MinIO)
- Bucket `analitica-datos`, prefijo `silver/sis/anio=YYYY/semestre=.../*.parquet`.
- 755 Parquet de ~100.000 filas (~75 M filas, ~900 MB, 2017–2025). Hay `_SUCCESS.json`
  que deben ignorarse.
- 21 columnas, TODAS de tipo string: ano, mes ("04"), region, provincia, ubigeo_distrito,
  distrito, cod_unidad_ejecutora, desc_unidad_ejecutora, cod_ipress, ipress, nivel_eess
  (0, I, II, III), plan_seguro, cod_servicio, desc_servicio, sexo, grupo_edad, atenciones,
  y columnas de linaje _anio_origen, _semestre_origen, _archivo_origen, _archivo_interno.
- No hay columna de fecha: el periodo se construye con ano + mes.
- Valores con tildes inconsistentes (ÁNCASH/ANCASH) y vacíos en provincia/distrito.

# Requisitos funcionales
1. Ingesta escalable: leer solo las columnas necesarias de cada Parquet y pre-agregar por
   mes al leer (no cargar 75 M filas en memoria). Fuente intercambiable MinIO/local.
2. Validación de calidad con reporte JSON (columnas requeridas, nulos, objetivo numérico
   y no negativo, duplicados, cobertura y continuidad temporal).
3. EDA reproducible: resumen JSON, reporte Markdown y gráficos PNG.
4. Preprocesamiento: normalizar texto y tildes, descartar inválidos, completar meses
   vacíos con 0, detectar el último mes incompleto, recortar outliers (IQR) por serie.
5. Features sin fuga de información: lags (1, 2, 3, 6, 12), medias y desvíos móviles
   (3, 6, 12), EWM, media expansiva, momentum, calendario cíclico, región y nivel como
   categóricas.
6. Modelo global XGBoost (una serie por región × nivel), partición temporal
   train/validación/test, early stopping, reentrenamiento final con todo el histórico.
7. Optimización con Optuna y validación cruzada de ventana expansiva.
8. Evaluación con MAE, RMSE, MAPE, sMAPE, WAPE (principal) y R², comparada con baselines
   naive y seasonal naive; métricas por serie y gráficos.
9. Persistencia en Joblib (bundle completo) y UBJSON (booster nativo).
10. Registro champion/challenger (local + MLflow); promover solo si mejora la métrica.
11. Pronóstico recursivo multi-mes y API FastAPI (/health, /model/info, /predict,
    /model/reload) con API key opcional.
12. Monitoreo: drift (PSI + Kolmogorov-Smirnov) y degradación → reentrenamiento.
13. Datos sintéticos con el mismo esquema Silver para desarrollar y probar sin MinIO.

# Arquitectura y estándares
- Monolito modular, paquete instalable con src layout:
  data/, features/, training/, persistence/, inference/, monitoring/, pipelines/, api/.
- Patrones: Pipeline, Strategy (algoritmos intercambiables), Factory, Repository,
  Adapter (MinIO, MLflow), Dependency Injection, Configuration (YAML + .env).
- Configuración tipada con Pydantic; secretos solo en .env (nunca en el código).
- CLI única: `python main.py <comando>` (ingest, validate, eda, preprocess, features,
  optimize, train, evaluate, register, predict, monitor, pipeline, serve, seed).
- Calidad: type hints, ruff, mypy, pytest (unitarias + extremo a extremo), pre-commit.
- Logging centralizado (consola + archivo rotativo); excepciones de dominio.

# Infraestructura
- Docker multi-stage, usuario no root, healthcheck.
- docker-compose para un único servidor donde MinIO YA corre como servicio systemd:
  conectar por host.docker.internal (host-gateway); servicios api, trainer (job),
  mlflow (artefactos en MinIO) y airflow (perfil); puertos solo en 127.0.0.1;
  carpetas del proyecto montadas para ver los resultados.
- DVC para el pipeline reproducible; GitLab CI (lint → test → build → deploy por SSH).
- DAGs de Airflow: entrenamiento mensual, monitoreo semanal, inferencia batch.
- Servidor: Ubuntu 24.04, proyecto en /u01/sis-mlops; Kong ocupa el puerto 8000.

# Entregables
Código completo, pruebas que pasen, README con arquitectura, comandos, metodología y
pasos de despliegue. Verificar todo de extremo a extremo antes de entregar.
````

**Peticiones posteriores** que completaron el proyecto (incluirlas desde el inicio en un
proyecto nuevo):

- Notebook de EDA sobre la capa Silver que reutilice el paquete (`notebooks/01_eda_silver_sis.ipynb`).
- Despliegue automatizado al VPS con GitHub Actions (además de GitLab CI).
- Script `check_deploy.sh` que verifica el servidor antes del primer entrenamiento (solo lee).
- Comandos `models` (lista versiones) y `promote N` (promoción manual) del registro local.
- Series que se entrenan pero no se publican (`inference.exclude_values`).
- Colección de Postman para consumir la API.

---

## 3. Arquitectura

### 3.1 Decisión arquitectónica (ADR-001)

**Monolito modular en Python**, no microservicios. Un único paquete instalable con módulos
separados por responsabilidad. MinIO, MLflow, Airflow y Kong son **servicios externos
integrados**, no componentes que se desarrollen. La separación por módulos permite migrar
después a servicios independientes sin reescribir.

Plantilla de ADR para el nuevo proyecto:

```markdown
### ADR-00N: <título>
- Contexto: <problema y restricciones>
- Decisión: <qué se elige>
- Alternativas descartadas: <cuáles y por qué>
- Consecuencias: <ventajas, costos, qué habilita después>
```

### 3.2 Vista lógica

```mermaid
flowchart LR
    subgraph MINIO["MinIO · data lake"]
        S["silver/<dominio>/<br/>Parquet particionado"]
    end
    subgraph APP["<proyecto> (monolito modular)"]
        direction TB
        D["data/<br/>ingesta · validación · preprocesamiento · EDA"]
        F["features/<br/>variables sin fuga"]
        T["training/<br/>split temporal · Strategy · Optuna · métricas"]
        P["persistence/<br/>Joblib + nativo · champion/challenger"]
        I["inference/<br/>predicción"]
        M["monitoring/<br/>drift · degradación"]
        A["api/<br/>FastAPI"]
        D --> F --> T --> P --> I --> A
        P --> M
    end
    S -->|"proyección + pre-agregación"| D
    P -.-> MLF["MLflow Registry"]
    A --> U["Usuarios / sistemas"]
    AF["Airflow"] -.->|orquesta CLI| APP
```

### 3.3 Responsabilidad de cada módulo

| Módulo | Responsabilidad | Archivos en sis-mlops |
|---|---|---|
| raíz del paquete | Configuración, CLI, logging, excepciones | `settings.py`, `cli.py`, `logging_config.py`, `exceptions.py` |
| `data/` | Leer, validar, limpiar, explorar, generar datos sintéticos | `minio_client`, `ingestion`, `validation`, `preprocessing`, `eda`, `synthetic` |
| `features/` | Transformador de variables (fit/transform), persistible | `feature_engineering` |
| `training/` | Partición, estrategias de modelo, evaluación, optimización | `split`, `trainer`, `evaluator`, `optimization` |
| `persistence/` | Guardar/cargar bundles, registro local y MLflow | `joblib_manager`, `model_registry`, `mlflow_pyfunc` |
| `inference/` | Cargar el champion y predecir | `predictor` |
| `monitoring/` | Drift de datos y degradación del modelo | `data_drift`, `model_performance` |
| `pipelines/` | Etapas y composición de pipelines | `steps`, `training_pipeline`, `inference_pipeline` |
| `api/` | Servicio REST y esquemas Pydantic | `main`, `schemas` |

### 3.4 Patrones de diseño

| Patrón | Aplicación | Clases |
|---|---|---|
| Pipeline | Etapas encadenables o ejecutables por separado | `Pipeline`, `PipelineStep`, `IngestStep`, `TrainStep`… |
| Strategy | Algoritmos intercambiables por configuración | `ModelStrategy` → `XGBoostStrategy`, `RandomForestStrategy` |
| Factory | Crear la estrategia o el repositorio según config | `ModelFactory`, `build_repository()` |
| Repository | Fuente de datos detrás de un contrato (`Protocol`) | `DataRepository`, `LocalParquetRepository`, `MinioParquetRepository` |
| Adapter | Envolver SDK externos | `MinioStorage`, `MLflowModelRegistry` |
| Dependency Injection | Las etapas reciben dependencias en un contexto | `PipelineContext(config, hyperparameters, settings, state, options)` |
| Configuration | YAML versionado + `.env` para secretos | `AppConfig`, `HyperparametersConfig`, `EnvSettings` |
| Facade / Service | Orquestar registro local + MLflow + MinIO | `ModelRegistryService`, `ModelService` (API) |

### 3.5 Pipelines

```
training   = ingest → validate → [eda] → preprocess → features → [optimize] → train → evaluate → [register]
inference  = [ingest → validate → preprocess] → predict
monitoring = [ingest → validate → preprocess → features] → monitor (→ retrain si corresponde)
```

Cada etapa lee su entrada del contexto en memoria o, si no está, del disco (`StageStore`).
Si falta, el error indica qué comando ejecutar: `No existe X. Ejecute primero: python main.py ingest`.

### 3.6 Flujo de artefactos

```
datasets/source/      Fuente local que simula Silver (o MinIO)
datasets/raw/         <entidad>_raw.parquet           ← ingest
datasets/interim/     <entidad>_mensual.parquet       ← preprocess
datasets/processed/   features.parquet + feature_engineer.joblib ← features
experiments/          best_params.json · optuna_trials.csv       ← optimize
models/               model.joblib · model.ubj · metadata.json · holdout_predictions.parquet ← train
models/registry/      registry.json · v0001/ · v0002/ …          ← register
reports/<etapa>/      <etapa>_report.json · PNG · CSV            ← cada etapa
logs/                 <paquete>.log (rotativo)
```

### 3.7 Vista de despliegue

```mermaid
flowchart TB
    subgraph HOST["Servidor · Ubuntu 24.04 · /u01"]
        MINIO["MinIO (systemd) :9000 / :9001"]
        KONG["Kong API Gateway :8000"]
        subgraph DOCKER["Docker Compose · /u01/<repo>/<proyecto>"]
            API["<proyecto>-api · 127.0.0.1:${API_PORT}"]
            TR["<proyecto>-trainer (job)"]
            MLF["<proyecto>-mlflow · 127.0.0.1:5000"]
            AF["<proyecto>-airflow (perfil) · 127.0.0.1:8080"]
        end
        VOL[("datasets · models · reports · experiments · logs")]
    end
    TR -->|host.docker.internal:9000| MINIO
    MLF -->|artefactos S3| MINIO
    API --- VOL
    TR --- VOL
    AF -->|ejecuta CLI| TR
    KONG -.->|publicación con HTTPS| API
    DEV["PC del desarrollador"] -->|túnel SSH| HOST
    CI["GitHub Actions / GitLab CI"] -->|lint · test · deploy SSH| HOST
```

---

## 4. Estructura de carpetas

```
<proyecto>/
├── .github/workflows/<proyecto>-deploy.yml   (en la raíz del repo si es monorepo)
├── airflow/dags/<paquete>_dags.py
├── config/
│   ├── config.yaml                Comportamiento (columnas, features, split, modelo, API…)
│   └── hyperparameters.yaml       Parámetros y espacio de búsqueda por algoritmo
├── datasets/{source,raw,interim,processed}/.gitkeep
├── docker/{mlflow,airflow}.Dockerfile
├── docs/PROMPT_Y_ARQUITECTURA.md
├── experiments/.gitkeep
├── logs/.gitkeep
├── models/.gitkeep
├── notebooks/01_eda_<fuente>.ipynb
├── postman/<proyecto>.postman_collection.json
├── reports/.gitkeep
├── src/<paquete>/
│   ├── __init__.py                __version__
│   ├── settings.py · cli.py · exceptions.py · logging_config.py
│   ├── data/ · features/ · training/ · persistence/ · inference/
│   ├── monitoring/ · pipelines/ · api/
├── tests/
│   ├── conftest.py                Fixtures con config aislada en tmp_path
│   ├── test_data.py · test_modeling.py · test_pipeline_e2e.py
├── .dockerignore · .editorconfig · .env.example · .gitattributes · .gitignore
├── .gitlab-ci.yml · .pre-commit-config.yaml
├── check_deploy.sh                Verificación del servidor (solo lectura)
├── docker-compose.yml · Dockerfile · dvc.yaml
├── main.py                        Punto de entrada único
├── pyproject.toml                 Fuente de verdad de dependencias y herramientas
├── requirements.txt · requirements-dev.txt
└── README.md
```

---

## 5. Nomenclaturas

### 5.1 Idioma

| Elemento | Idioma | Ejemplo |
|---|---|---|
| Identificadores (clases, funciones, variables, módulos) | Inglés | `DataIngestor`, `temporal_split`, `feature_engineering.py` |
| Columnas del dominio | Las de la fuente | `ano`, `mes`, `region`, `nivel_eess`, `atenciones` |
| Docstrings, comentarios, logs, excepciones, mensajes CLI | Español | `"No existe {path}. Ejecute primero: python main.py ingest"` |
| Reportes, gráficos, documentación, commits | Español | `real_vs_predicho.png`, `importancia_variables.png` |
| Tags de la API | Español | `tags=["sistema"]`, `tags=["modelo"]` |

### 5.2 Código Python

| Elemento | Convención | Ejemplos |
|---|---|---|
| Proyecto / repo / imagen / contenedor | kebab-case | `sis-mlops`, `sis-mlops-api` |
| Paquete y módulos | snake_case | `sis_mlops`, `model_registry.py` |
| Clases | PascalCase + sufijo de rol | ver tabla 5.3 |
| Funciones y métodos | snake_case, verbo | `build_repository`, `load_config`, `should_promote` |
| Métodos internos | prefijo `_` | `_aggregate`, `_prepare`, `_fit` |
| Constantes de módulo | UPPER_SNAKE | `PERIOD_COLUMN`, `FORECAST_COLUMN`, `PREDICTION_COLUMN`, `DEFAULT_CONFIG_FILE` |
| Matrices de ML | `X`, `y`, `X_val`, `y_val` (se ignora N803/N806) | |
| Atributos aprendidos | sufijo `_` (estilo scikit-learn) | `feature_names_` |
| Logger | `logger = get_logger(__name__)` | |
| Atributos de clase de estrategia | `ClassVar` | `name: ClassVar[str] = "xgboost"` |

### 5.3 Sufijos de clases por rol

| Sufijo | Rol | Ejemplos |
|---|---|---|
| `...Config` | Sección del YAML (Pydantic, `extra="forbid"`) | `DataConfig`, `SplitConfig`, `ModelConfig` |
| `...Settings` | Variables de entorno | `EnvSettings` |
| `...Step` | Etapa del pipeline | `IngestStep`, `TrainStep`, `MonitorStep` |
| `...Strategy` | Algoritmo intercambiable | `XGBoostStrategy`, `RandomForestStrategy` |
| `...Factory` | Creación de objetos | `ModelFactory` |
| `...Repository` | Acceso a datos | `MinioParquetRepository` |
| `...Registry` | Registro de modelos | `LocalModelRegistry`, `MLflowModelRegistry` |
| `...Service` | Fachada que orquesta varios componentes | `ModelRegistryService`, `ModelService` |
| `...Report` | Resultado serializable a JSON | `IngestionReport` |
| `...Error` | Excepción de dominio | `DataValidationError`, `ModelNotFoundError` |
| `...Request` / `...Response` | Esquemas de la API | `PredictRequest`, `HealthResponse` |
| Sustantivo de agente | Componente que transforma | `DataIngestor`, `DataValidator`, `Preprocessor`, `FeatureEngineer`, `Predictor` |

### 5.4 Archivos y artefactos

| Tipo | Patrón | Ejemplos |
|---|---|---|
| Particiones de datos | `anio=YYYY/<entidad>_<fuente>_YYYY/part-NNN-NNNNN.parquet` | `anio=2024/atenciones_sis_2024/part-001-00001.parquet` |
| Datasets intermedios | `<entidad>_<estado>.parquet` | `atenciones_raw.parquet`, `atenciones_mensual.parquet`, `features.parquet` |
| Transformadores | `<componente>.joblib` | `feature_engineer.joblib` |
| Modelo | `model.joblib` (bundle) + `model.<nativo>` | `model.ubj` (XGBoost UBJSON) |
| Versiones del registro | `models/registry/vNNNN/` (4 dígitos) | `v0001/`, `registry.json` |
| Reportes de etapa | `reports/<etapa>/<etapa>_report.json` | `reports/validation/validation_report.json` |
| Pronósticos | `forecast_<YYYYMM>_h<horizonte>.{csv,parquet}` | `forecast_202507_h3.csv` |
| Gráficos de EDA | `NN_<descripcion>.png` | `01_tendencia_mensual.png`, `02_estacionalidad.png` |
| Notebooks | `NN_<tema>_<fuente>.ipynb` | `01_eda_silver_sis.ipynb` |
| Log | `logs/<paquete>.log` | `sis_mlops.log` |
| Dockerfiles auxiliares | `docker/<servicio>.Dockerfile` | `mlflow.Dockerfile`, `airflow.Dockerfile` |
| Workflow | `.github/workflows/<proyecto>-deploy.yml` | `sis-mlops-deploy.yml` |

### 5.5 Infraestructura y servicios

| Elemento | Patrón | Ejemplos |
|---|---|---|
| Proyecto Compose | `name: <proyecto>` | `sis-mlops` |
| Contenedores | `<proyecto>-<servicio>` | `sis-mlops-api`, `sis-mlops-mlflow`, `sis-mlops-trainer` |
| Perfiles Compose | por propósito | `jobs`, `airflow`, `local-minio` |
| DAG de Airflow | `<paquete>_<propósito>` | `sis_mlops_training`, `sis_mlops_monitoring`, `sis_mlops_batch_inference` |
| Experimento MLflow | `<dominio>-<entidad>-<tarea>` | `sis-atenciones-forecast` |
| Modelo registrado MLflow | `<dominio>-<algoritmo>-<entidad>` | `sis-xgb-atenciones` |
| Alias del modelo | `champion` | |
| Buckets MinIO | por propósito | `analitica-datos` (bronze/silver/gold), `mlflow`, `mlops-artifacts` |
| Ruta en el servidor | `/u01/<repo>` o `/u01/<proyecto>` | `/u01/sum/sis-mlops` |
| Comandos CLI | verbo en inglés, una palabra | `ingest`, `train`, `predict`, `promote` |
| Endpoints | sustantivos en minúsculas | `/health`, `/model/info`, `/predict`, `/model/reload` |

### 5.6 Variables de entorno

| Prefijo | Uso | Ejemplos |
|---|---|---|
| `{{PREFIJO_ENV}}` (`SIS_`) | Propias del proyecto | `SIS_ENV`, `SIS_DATA_SOURCE`, `SIS_PROJECT_ROOT`, `SIS_CONFIG_PATH`, `SIS_IMAGE` |
| `MINIO_` | Conexión a MinIO | `MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MINIO_SECURE` |
| `MLFLOW_` | MLflow | `MLFLOW_TRACKING_URI`, `MLFLOW_BUCKET`, `MLFLOW_PORT` |
| `API_` | Exposición de la API | `API_KEY`, `API_BIND`, `API_PORT` |
| sin prefijo | Estándar | `LOG_LEVEL` |
| Secrets de CI | `VPS_` / `CONTABO_` | `VPS_HOST`, `VPS_USER`, `VPS_SSH_KEY`, `VPS_PORT` |

`SIS_ENV` acepta solo: `development | test | staging | production`.

---

## 6. Estándares de código Python

### 6.1 Reglas generales

- Python `>=3.11`; desarrollo en 3.13, imagen Docker en 3.12.
- **src layout** e instalación editable: `pip install -e ".[dev]"`.
- `from __future__ import annotations` en todos los módulos **excepto** `api/main.py`
  (FastAPI necesita evaluar las anotaciones de las dependencias).
- Type hints en todas las firmas; `X | None` en lugar de `Optional`; `list[str]` en lugar de `List`.
- `pathlib.Path` siempre (regla ruff `PTH`), nunca `os.path`.
- Fechas con zona horaria: `datetime.now(UTC)`.
- `print` prohibido: usar `logger` con formato perezoso (`logger.info("Guardado %s (%d filas)", path, n)`).
- Imports pesados diferidos dentro de las etapas (CLI rápida): permitido con `PLC0415`.
- Docstring de módulo que explica su responsabilidad y, si aplica, el patrón que implementa.
- Separadores visuales en módulos largos:
  ```python
  # =============================================================================
  # Strategy
  # =============================================================================
  ```
- Contratos con `abc.ABC` + `@abstractmethod` o `typing.Protocol`.
- Resultados serializables con `@dataclass` y método `save(path)` / `to_dict()`.
- JSON siempre con `indent=2, ensure_ascii=False, default=str`, codificación `utf-8`.

### 6.2 Configuración tipada

- Cada sección del YAML es un modelo Pydantic que hereda de `_StrictModel`
  (`ConfigDict(extra="forbid")`): un error de tipeo en el YAML falla al cargar.
- Validaciones con `Field(ge=, le=, gt=)`, `@field_validator` y `@model_validator`.
- Enumeraciones con `Literal[...]` (`Literal["local", "minio"]`, `Literal["mae", "rmse", "wape", …]`).
- Secretos como `SecretStr`; nunca se registran en logs.
- Rutas relativas a la raíz del proyecto; la raíz se encuentra buscando `config/config.yaml`
  hacia arriba o con `<PREFIJO>_PROJECT_ROOT`.
- Accesores cacheados con `@lru_cache(maxsize=1)`: `get_config()`, `get_settings()`, `get_hyperparameters()`.
- Overrides del entorno sobre el YAML (p. ej. `SIS_DATA_SOURCE` reemplaza `data.source`).

### 6.3 Excepciones

```python
class SisMlopsError(Exception): ...            # base del proyecto
class ConfigurationError(SisMlopsError): ...
class DataSourceError(SisMlopsError): ...
class DataValidationError(SisMlopsError): ...  # lleva el reporte
class ModelNotFoundError(SisMlopsError): ...
class PipelineError(SisMlopsError): ...        # lleva la etapa y la excepción original
```

La CLI captura `SisMlopsError`, registra el mensaje y sale con código 1, sin traza.
Siempre `raise ... from exc` al envolver errores.

### 6.4 Logging

- Formato: `%(asctime)s | %(levelname)-8s | %(name)s | %(message)s`.
- Consola (stderr) + `RotatingFileHandler` (10 MB × 5, UTF-8) en `logs/<paquete>.log`.
- Loggers ruidosos en `WARNING`: `urllib3`, `botocore`, `matplotlib`, `alembic`, `PIL`, `git`, `httpx`.
- `logging.captureWarnings(True)`.

### 6.5 Herramientas de calidad (`pyproject.toml`)

```toml
[tool.ruff]
line-length = 100
target-version = "py311"
src = ["src", "tests"]
extend-exclude = ["notebooks"]

[tool.ruff.lint]
select = ["E", "F", "W", "I", "B", "UP", "N", "SIM", "C4", "RUF", "PTH", "PL"]
ignore = ["B008", "N803", "N806", "PLR0913", "PLR0917", "PLC0415", "PLR2004",
          "RUF001", "RUF002", "RUF003"]   # RUF00x: textos en español

[tool.ruff.lint.isort]
known-first-party = ["<paquete>"]

[tool.mypy]
python_version = "3.11"
mypy_path = "src"
packages = ["<paquete>"]
ignore_missing_imports = true
warn_unused_ignores = true
warn_redundant_casts = true
no_implicit_optional = true
check_untyped_defs = true
plugins = ["pydantic.mypy"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers"
markers = ["integration: pruebas de extremo a extremo (más lentas)"]

[tool.coverage.run]
source = ["<paquete>"]
branch = true
```

- **pre-commit**: `trailing-whitespace`, `end-of-file-fixer`, `check-yaml --unsafe`,
  `check-added-large-files --maxkb=1024`, `detect-private-key`, `ruff --fix`, `ruff-format`.
- **.editorconfig**: UTF-8, LF, 4 espacios; 2 espacios en YAML/JSON/TOML.
- **.gitattributes**: `* text=auto eol=lf` (se desarrolla en Windows y se despliega en Linux)
  y `binary` para `*.parquet`, `*.joblib`, `*.ubj`, `*.png`.
- Dependencias: rangos mínimos (`>=`) y techo solo cuando hay una incompatibilidad conocida
  (`mlflow>=2.16,<3`, `sqlalchemy>=2.0,<2.1`), con un comentario que explique por qué.
  Extras: `dev`, `notebooks`, `dvc`. `requirements*.txt` solo reflejan `pyproject.toml`.

### 6.6 Pruebas

- `conftest.py` crea una configuración **aislada en `tmp_path`**: `EnvSettings(_env_file=None, sis_env="test", sis_data_source="local")`,
  MLflow y subida a MinIO desactivados, split y ventanas reducidos, hiperparámetros livianos
  (`n_estimators=120`).
- Datos de prueba con el generador sintético (mismo esquema que la fuente real).
- Tres archivos: `test_data.py` (ingesta, validación, preprocesamiento), `test_modeling.py`
  (features, estrategias, métricas, registro), `test_pipeline_e2e.py` (pipeline completo + API con `httpx`).
- Marcador `integration` para las pruebas lentas.
- sis-mlops: 28 pruebas.

---

## 7. Buenas prácticas de Machine Learning

| Práctica | Cómo se aplicó |
|---|---|
| Sin fuga de información | Cada fila del periodo *t* usa solo datos hasta *t − horizonte* |
| Partición temporal | train → validación (early stopping) → test. Nunca aleatoria |
| CV temporal | Ventana expansiva (`cv_folds`) para Optuna |
| Baselines obligatorios | *Naive* (último valor) y *seasonal naive* (mismo mes del año anterior) |
| Métrica principal robusta a escala | WAPE = Σ\|y − ŷ\| / Σ\|y\|; además MAE, RMSE, MAPE, sMAPE, R² |
| Métricas por grupo | `metrics_by_group.csv` para detectar series problemáticas |
| Reentrenamiento final | `refit_on_full_data` con el número óptimo de árboles |
| Modelo global | Un solo modelo para todas las series; grupo como categórica nativa |
| Pronóstico multi-paso | Recursivo: cada predicción alimenta los lags siguientes |
| Predicciones no negativas | `np.clip(preds, 0, None)` |
| Reproducibilidad | `random_state` en config; DVC; params en YAML; metadatos con versiones |
| Gobierno | Champion/challenger: se promueve solo si mejora la métrica (`promotion_tolerance`) |
| Trazabilidad | `metadata.json` con métricas, parámetros, features, fechas, versión del paquete |
| Calidad de datos | Validación que falla el pipeline (`fail_on_error`) y reporte JSON por etapa |
| Monitoreo | PSI (umbral 0,2) + KS (p < 0,05); drift si > 30 % de variables; degradación > 15 % |
| Experimentos documentados | Lo que se probó y se descartó queda en `config.yaml` y en `docs/` |
| Entrenar ≠ publicar | Series ruidosas se usan para entrenar pero se excluyen de la salida (`inference.exclude_values`) |
| Datos sintéticos | Mismo esquema que la fuente: desarrollo y CI sin acceso al data lake |

**Resultados de referencia (datos reales, test jul–dic 2025)**: XGBoost WAPE 4,85 % frente a
6,44 % del mejor baseline (~25 % menos error), R² 0,991.

**Experimentos descartados**: transformación `log1p` del objetivo (WAPE empeora de 4,8 % a
8,8 %); excluir `nivel_eess = 0` del entrenamiento (empeora los niveles I/II/III).

---

## 8. Configuración: YAML y .env

### 8.1 Secciones de `config/config.yaml`

```yaml
project:        {name, version, random_state}
paths:          {source, raw, interim, processed, models, experiments, reports, logs}
data:
  source: local                     # local | minio
  minio:        {bucket, prefix}
  local:        {pattern: "**/*.parquet"}
  columns:      {date_column | year_column + month_column, target_column,
                 group_columns, categorical_columns, monthly_target}
  ingestion:    {select_columns: true, aggregate_on_read: true, count_column}
  validation:   {min_rows, min_months, max_null_ratio, max_duplicate_ratio,
                 allow_negative_target, fail_on_error}
preprocessing:  {unknown_label, strip_accents, drop_duplicates, fill_missing_months,
                 drop_incomplete_last_month, incomplete_month_ratio, exclude_values,
                 outliers: {method: iqr, factor: 3.0}}
features:       {horizon, lags, rolling_windows, ewm_alpha, calendar_features,
                 include_group_features, drop_warmup}
split:          {validation_months, test_months, cv_folds}
model:          {algorithm, target_transform, early_stopping_rounds, refit_on_full_data}
evaluation:     {primary_metric, promotion_tolerance}
mlflow:         {enabled, required, experiment_name, registered_model_name, champion_alias}
artifacts:      {upload_to_minio, bucket, prefix}
inference:      {default_horizon, max_horizon, exclude_values}
monitoring:     {current_window_months, psi_threshold, ks_pvalue_threshold,
                 drift_share_threshold, max_metric_degradation}
api:            {title, host, port}
```

Regla: **comentar en el YAML el porqué** de cada valor no obvio, con el dato que lo justifica.

### 8.2 `config/hyperparameters.yaml`

```yaml
optimization: {n_trials: 30, timeout_seconds: 1800}
models:
  xgboost:
    params:       {n_estimators: 1000, learning_rate: 0.05, max_depth: 6, subsample: 0.8,
                   colsample_bytree: 0.8, objective: reg:squarederror, tree_method: hist, n_jobs: -1}
    search_space: {learning_rate: {type: float, low: 0.01, high: 0.3, log: true},
                   max_depth: {type: int, low: 3, high: 10}, ...}
  random_forest:
    params: {...}
    search_space: {...}
```

### 8.3 `.env.example` (versionado; `.env` nunca)

```dotenv
SIS_ENV=development                  # development | test | staging | production
SIS_DATA_SOURCE=local                # local | minio
LOG_LEVEL=INFO

MINIO_ENDPOINT=localhost:9000        # en Docker: host.docker.internal:9000
MINIO_ACCESS_KEY=cambiar
MINIO_SECRET_KEY=cambiar
MINIO_SECURE=false
MLFLOW_BUCKET=mlflow

MLFLOW_TRACKING_URI=sqlite:///mlruns.db   # en Docker: http://mlflow:5000

# API_KEY=una-clave-larga-y-aleatoria
API_BIND=127.0.0.1
API_PORT=8000
```

---

## 9. Infraestructura, CI/CD y despliegue

### 9.1 CLI (punto de control único)

```bash
python main.py seed                      # datos sintéticos
python main.py ingest | validate | eda | preprocess | features
python main.py optimize --n-trials 30
python main.py train | evaluate | register
python main.py models                    # versiones del registro
python main.py promote 2                 # promoción manual
python main.py predict --horizon 3
python main.py monitor --retrain
python main.py pipeline --eda --optimize
python main.py serve
python main.py info
```

`main.py` funciona con o sin instalación (agrega `src/` al `sys.path` si hace falta). El
paquete también expone el script `<proyecto>` en `[project.scripts]`.

### 9.2 Dockerfile

- `# syntax=docker/dockerfile:1.7`, `ARG PYTHON_VERSION=3.12`.
- Etapa `builder`: `pip wheel` del paquete. Etapa `runtime`: `python:<v>-slim`.
- `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`, `<PREFIJO>_PROJECT_ROOT=/app`, `<PREFIJO>_ENV=production`.
- Paquetes de sistema mínimos (`libgomp1` para XGBoost, `curl` para el healthcheck).
- Usuario `appuser` UID 1000; `chown` de las carpetas de datos.
- Etiquetas `org.opencontainers.image.*`, `EXPOSE`, `HEALTHCHECK` contra `/health`.
- `.dockerignore` excluye `.venv`, `.env`, cachés, `datasets`, `models`, `reports`, `notebooks`, `tests`.

### 9.3 docker-compose

- Bloque común con ancla YAML `x-<proyecto>-common: &<proyecto>-common` (imagen, env_file,
  `extra_hosts: host.docker.internal:host-gateway`, volúmenes).
- Carpetas del host montadas (`./datasets`, `./models`, `./reports`, `./experiments`,
  `./logs`, `./config:ro`) con dueño UID 1000.
- Servicios: `api` (restart unless-stopped), `trainer` (perfil `jobs`, entrypoint `python main.py`),
  `mlflow` (backend SQLite en volumen, artefactos en MinIO), `airflow` (perfil `airflow`,
  zona horaria `America/Lima`), `minio` + `minio-init` (perfil `local-minio`, solo desarrollo).
- Todos los puertos ligados a `127.0.0.1`; el de la API es configurable (`API_PORT`).

### 9.4 CI/CD

**GitHub Actions** (`.github/workflows/<proyecto>-deploy.yml`):

- Disparadores: `push` a `main` filtrado por `paths: <proyecto>/**`, `pull_request` y
  `workflow_dispatch` con entradas booleanas (`entrenar`, `optimizar`).
- `concurrency` con `cancel-in-progress: false` (nunca cortar un despliegue).
- Job `ci`: setup-python con caché de pip → `ruff check` → `ruff format --check` → `mypy` → `pytest --cov`.
- Job `deploy` (solo `main`, `environment: production`): SSH con `appleboy/ssh-action`,
  `git reset --hard $SHA`, verificar que exista `.env`, `docker compose build/up`,
  entrenamiento opcional, **healthcheck dentro del contenedor** con reintentos, `docker image prune`.
- Secrets: `VPS_HOST`, `VPS_USER`, `VPS_SSH_KEY`, `VPS_PORT`; variable `VPS_REPO_PATH`.

**GitLab CI** (`.gitlab-ci.yml`): `lint → test → build (Container Registry) → deploy (manual, SSH)`,
con reportes JUnit y Cobertura.

### 9.5 DVC

`dvc.yaml` con una etapa por comando (`ingest`, `validate`, `preprocess`, `features`,
`train`, `evaluate`), declarando `deps` (código y datos), `params` (secciones del YAML),
`outs` y `metrics`/`plots` (`cache: false`).

### 9.6 Airflow

- Un archivo `airflow/dags/<paquete>_dags.py` con `BashOperator` que llama a la CLI
  (`cd $PROJECT && python main.py <comando>`): Airflow solo orquesta, la lógica vive en el paquete.
- `default_args`: `retries=1`, `retry_delay=10 min`, `execution_timeout=3 h`; `catchup=False`; tags.
- Entrenamiento mensual (día 5, tras la carga a Silver: `0 3 5 * *`), monitoreo semanal,
  inferencia batch mensual.

### 9.7 Seguridad del servidor

- Proyecto en `/u01/<proyecto>`, nunca dentro de la carpeta de datos de MinIO.
- MinIO debe escuchar en `0.0.0.0:9000` para que Docker lo alcance; `ufw` permite el 9000
  solo desde las redes de Docker (`172.16.0.0/12`).
- API, MLflow y Airflow solo en `127.0.0.1`; acceso por túnel SSH; publicación externa por
  Kong o proxy inverso con HTTPS y `API_KEY`.
- Usuario de despliegue sin root con acceso a Docker.
- `check_deploy.sh`: script de solo lectura que, antes del primer entrenamiento, revisa los
  archivos del proyecto, restos copiados desde Windows, `.env`, permisos (UID 1000), Docker,
  MinIO y la conexión desde un contenedor al bucket.

---

## 10. Git y commits

- **Conventional Commits en español**, verbo en infinitivo y en minúscula:
  ```
  chore: configurar proyecto <proyecto> (dependencias, config y estructura)
  feat: agregar paquete <paquete> para <objetivo>
  test: agregar pruebas unitarias y de extremo a extremo del pipeline
  feat: agregar notebook de EDA de la capa Silver
  feat: agregar despliegue con Docker Compose, MLflow, Airflow y DVC
  chore: agregar script de verificación del despliegue en el VPS
  docs: agregar README y documento de arquitectura
  feat: agregar despliegue automatizado al VPS con GitHub Actions
  fix: fijar SQLAlchemy <2.1 para que el servidor MLflow arranque
  ```
- Tipos: `feat`, `fix`, `chore`, `docs`, `test`, `refactor`.
- Autor: el usuario (correo noreply de GitHub); sin líneas `Co-Authored-By`.
- Un commit por fase lógica, en el orden en que se construye el proyecto.
- `.gitignore`: datos, modelos, reportes, experimentos y logs fuera de Git (se conservan
  las carpetas con `.gitkeep`); `.env`, `.venv`, cachés y `mlruns` también.

---

## 11. Checklist del nuevo proyecto

**Estructura y configuración**
- [ ] Nombres definidos: proyecto (kebab), paquete (snake), prefijo de entorno
- [ ] src layout, `pyproject.toml` con extras `dev`, `notebooks`, `dvc` y script de consola
- [ ] `config.yaml` y `hyperparameters.yaml` validados por Pydantic con `extra="forbid"`
- [ ] `.env.example` completo; `.env` en `.gitignore` y `.dockerignore`
- [ ] `.editorconfig`, `.gitattributes` (LF), `.pre-commit-config.yaml`

**Código**
- [ ] Módulos `data`, `features`, `training`, `persistence`, `inference`, `monitoring`, `pipelines`, `api`
- [ ] Patrones Pipeline, Strategy, Factory, Repository, Adapter, DI aplicados
- [ ] Excepciones de dominio y logging centralizado
- [ ] Generador de datos sintéticos con el esquema real
- [ ] Reporte JSON por etapa en `reports/<etapa>/`

**ML**
- [ ] Partición temporal (o estratificada, si no es serie) sin fuga de información
- [ ] Baselines y métrica principal justificada
- [ ] Optuna con CV adecuada al problema
- [ ] Persistencia Joblib + formato nativo; `metadata.json`
- [ ] Registro champion/challenger + comandos `models` / `promote`
- [ ] Monitoreo de drift y degradación

**Calidad**
- [ ] `ruff check`, `ruff format --check`, `mypy` y `pytest` en verde
- [ ] Pruebas unitarias + extremo a extremo con configuración aislada

**Despliegue**
- [ ] Dockerfile multi-stage, no root, healthcheck
- [ ] Compose con perfiles y puertos en `127.0.0.1`; puertos libres verificados en el servidor
- [ ] CI/CD (GitHub Actions y/o GitLab) con healthcheck post-despliegue
- [ ] `dvc.yaml`, DAGs de Airflow, `check_deploy.sh`
- [ ] Colección de Postman

**Documentación**
- [ ] README: arquitectura, estructura, datos, instalación, comandos, metodología, API, despliegue, plan por fases
- [ ] `docs/PROMPT_Y_ARQUITECTURA.md`: algoritmo, ADR, diagramas, resultados reales, experimentos

---

## 12. Lecciones aprendidas

| Problema | Solución | Aplicar en el nuevo proyecto |
|---|---|---|
| ~75 M filas no caben en pandas | Proyección de columnas + pre-agregación por archivo (→ 82 mil filas) | Diseñar la ingesta según el volumen desde el inicio |
| Todas las columnas Silver son `str` | Conversión explícita y reporte de inválidos | Validar tipos en la ingesta, no suponerlos |
| Tildes inconsistentes (ÁNCASH/ANCASH) | `strip_accents` en el preprocesamiento | Normalizar texto antes de agrupar |
| Último mes incompleto distorsiona el modelo | Descartarlo si < 60 % de la mediana | Detectar periodos parciales |
| MAPE global de 54 % | Venía de 15 series ínfimas (nivel 0), no del modelo | Revisar métricas por grupo antes de concluir |
| Excluir el nivel 0 empeoraba el resto | Entrenar con él y no publicarlo (`inference.exclude_values`) | Separar "qué se entrena" de "qué se publica" |
| MLflow 2.x no arranca con SQLAlchemy 2.1 | `sqlalchemy>=2.0,<2.1` | Fijar techos solo ante incompatibilidades comprobadas |
| Puerto 8000 ocupado por Kong | API en 8010 vía `API_PORT` | Puertos configurables; revisar `ss -tlnp` antes |
| Healthcheck fallaba por el puerto del host | Ejecutar `curl` dentro del contenedor (`docker compose exec -T api`) | Verificar salud sin depender del puerto publicado |
| Contenedores no llegaban a MinIO | `host.docker.internal:host-gateway` + MinIO en `0.0.0.0` + regla `ufw` | Documentar la red host ↔ Docker |
| `.venv` y cachés de Windows copiados al servidor | `check_deploy.sh` los detecta | Desplegar por Git, no copiando carpetas |
| Champion entrenado en Windows bloqueaba al nuevo | Respaldar `models/` antes del primer entrenamiento en el servidor | Empezar el registro limpio en cada entorno |
| `log1p` del objetivo empeoró el WAPE | Se dejó como opción (`target_transform`) pero en `none` | Dejar experimentos como opciones de config, documentados |
