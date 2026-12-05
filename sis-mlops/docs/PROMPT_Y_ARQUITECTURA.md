# sis-mlops · prompt, arquitectura y decisiones

Documento técnico del proyecto: qué algoritmo se usa y por qué, las decisiones de
arquitectura, el prompt con el que se construyó, los resultados y los experimentos
descartados. El README explica cómo usarlo.

## 1. Problema

Pronosticar las atenciones mensuales del SIS para planificar presupuesto, personal e
insumos por región y nivel de establecimiento (0, I, II, III). Es una regresión sobre 100
series de tiempo mensuales (25 regiones × 4 niveles), con horizonte de 1 a 12 meses.

## 2. Algoritmo

**XGBoost Regressor global**: un solo modelo para todas las series, con región y nivel como
variables categóricas nativas (`enable_categorical=True`).

- Un modelo global aprende patrones compartidos (estacionalidad, efecto de la pandemia) con
  más datos que 100 modelos individuales, y las series pequeñas se benefician de las grandes.
- Los árboles con gradiente capturan interacciones no lineales entre lags, estacionalidad y
  región sin especificarlas a mano.
- Early stopping sobre una validación temporal decide el número de árboles; el modelo final
  se reentrena con todo el histórico usando ese número.
- `objective: reg:squarederror`, `tree_method: hist`. El formato nativo (UBJSON) permite
  cargar el booster sin pickle.

**Alternativa (Strategy):** Random Forest, con `model.algorithm: random_forest`. Comparte el
contrato `ModelStrategy` (`fit`, `predict`, `feature_importance`, `save_native`).

**Limitación conocida:** los árboles no extrapolan. Si una serie crece por encima de todo lo
visto, el modelo la subestima; los lags y la media expansiva la anclan a su nivel reciente,
pero un cambio estructural fuerte exige reentrenar (lo detecta el monitoreo).

## 3. Prompt

Construido con la plantilla `PLANTILLA_NUEVO_PROYECTO_MLOPS.md` (raíz del repositorio),
sección 1, con los valores del proyecto de referencia:

````markdown
# Rol
Actúa como ingeniero de MLOps senior. Construye un proyecto Python completo, listo para
producción, aplicando las mejores prácticas de arquitectura, desarrollo y MLOps.
Trabaja por fases, verifica cada una y no entregues nada que no hayas ejecutado.

# Objetivo
Proyecto `sis-mlops` (paquete `sis_mlops`): atenciones mensuales del SIS (Perú) con
aprendizaje supervisado (regresión sobre series de tiempo) usando XGBoost Regressor, desde la
capa Silver de un data lake en MinIO hasta una API de predicción, con orquestación, registro
de modelos y monitoreo.

# Datos
- Fuente: MinIO, bucket `analitica-datos`, prefijo `silver/sis/` (Parquet particionado
  `anio=YYYY/...`). Ignorar archivos que no sean `*.parquet` (p. ej. `_SUCCESS.json`).
- Esquema: 21 columnas `str` (ano, mes, region, … atenciones, columnas de linaje).
- Objetivo: `atenciones`. Granularidad: `region × nivel_eess`.
- Ingesta que NO cargue todo en memoria: proyección de columnas y pre-agregación por archivo.
- Problemas de calidad: tildes, vacíos, tipos en texto, meses incompletos.

# Requisitos funcionales
1. Ingesta escalable con fuente intercambiable (MinIO / disco local) tras un mismo contrato.
2. Validación de calidad con reporte JSON. Falla si no se cumplen las reglas.
3. EDA reproducible: resumen JSON, reporte Markdown y gráficos PNG.
4. Preprocesamiento: normalizar texto, descartar inválidos, completar huecos, detectar
   periodos incompletos y tratar outliers (IQR configurable).
5. Feature engineering sin fuga de información; el transformador se persiste con el modelo.
6. Partición temporal train/validación/test, early stopping y reentrenamiento final.
7. Optuna (TPE + pruning) con validación cruzada de ventana expansiva.
8. Evaluación con varias métricas (WAPE como principal) contra baselines; métricas por grupo.
9. Persistencia: Joblib (bundle completo) y formato nativo del algoritmo.
10. Registro champion/challenger local + MLflow; comandos para listar y promover.
11. Inferencia multi-paso y API FastAPI: /health, /model/info, /predict, /model/reload.
12. Monitoreo: drift (PSI + KS) y degradación → reentrenamiento condicional.
13. Datos sintéticos con el mismo esquema de la fuente.

# Arquitectura y estándares
Monolito modular con src layout; patrones Pipeline, Strategy, Factory, Repository, Adapter,
DI y Configuration; Pydantic; CLI Typer; ruff, mypy, pytest, pre-commit; logging
centralizado y excepciones de dominio. Código en inglés; textos en español.

# Infraestructura
Dockerfile multi-stage no root con HEALTHCHECK; Compose (api, trainer, mlflow, airflow);
puertos en 127.0.0.1; DVC; CI/CD lint → test → build → deploy por SSH; DAGs de Airflow.
Servidor: VPS Contabo Ubuntu 24.04, dominio datathink.ing.

# Entregables
Código, pruebas que pasen, README y este documento, verificados de extremo a extremo.
````

## 4. Decisiones de arquitectura

### ADR-001: monolito modular
- Contexto: un equipo pequeño, un solo servidor y un dominio acotado (un modelo, una API).
- Decisión: un paquete Python instalable con módulos por responsabilidad (`data`,
  `features`, `training`, `persistence`, `inference`, `monitoring`, `pipelines`, `api`).
- Alternativas descartadas: microservicios por etapa (latencia, despliegue y observabilidad
  multiplicados sin beneficio a esta escala).
- Consecuencias: una sola imagen sirve a la API y al trainer; los límites entre módulos
  permiten separar servicios después sin reescribir.

### ADR-002: ingesta con proyección y pre-agregación por archivo
- Contexto: ~75 M de filas en Silver; pandas no las carga en la memoria del servidor.
- Decisión: leer solo 5 columnas por archivo y agregar por mes × región × nivel antes de
  concatenar; volver a agregar al final (un grupo aparece en varios archivos).
- Alternativas descartadas: Spark o Dask (otra infraestructura para un resultado de ~12 mil
  filas); DuckDB sobre S3 (viable, pero añade otra dependencia y otro dialecto).
- Consecuencias: la ingesta escala con el número de archivos, no con el de filas.

### ADR-003: el registro local manda; MLflow es opcional
- Contexto: la API debe arrancar aunque MLflow no esté disponible.
- Decisión: `models/registry/` con `registry.json` es la fuente de verdad del champion;
  MLflow recibe la misma corrida y el alias `champion` (`mlflow.required: false`).
- Consecuencias: la API no depende de MLflow en tiempo de ejecución; un fallo de MLflow
  solo genera un aviso (o detiene el registro si `required: true`).

### ADR-004: el bundle lleva la historia mensual
- Contexto: el pronóstico recursivo necesita los últimos meses de cada serie (lags hasta
  12 meses y la media expansiva).
- Decisión: el `ModelBundle` guarda el modelo, el `FeatureEngineer` ajustado y la serie
  mensual con que se entrenó (~10 mil filas).
- Consecuencias: la API pronostica sin leer el data lake. `predict --refresh` vuelve a
  leer la fuente para partir del último mes disponible.

### ADR-005: red propia del proxy en el VPS
- Contexto: el VPS comparte Caddy con otros proyectos; la red `edge` común deja que
  cualquier contenedor alcance a los demás.
- Decisión: la API se une a `edge-sis-mlops`, a la que solo se conecta Caddy. MLflow y
  Airflow quedan en la red interna y en `127.0.0.1`.
- Consecuencias: solo la API es pública (HTTPS); MLflow, sin autenticación propia, nunca.

### ADR-006: CI con llave de un solo comando
- Contexto: GitHub Actions necesita desplegar sin tener una shell en el servidor.
- Decisión: la llave de CI está restringida en `authorized_keys` con
  `command="/opt/sis-mlops/bin/recibir-despliegue.sh"`; el receptor (fuera del repositorio)
  solo acepta `desplegar <sha> [entrenar] [optimizar]`, comprueba que el commit esté en
  `main` y despliega con un candado.
- Alternativas descartadas: `appleboy/ssh-action` con un script arbitrario (la llave
  filtrada daría una shell).

## 5. Diagramas

Vista lógica y de despliegue: README, secciones 1 y 8.2.

```mermaid
sequenceDiagram
    participant AF as Airflow / CLI
    participant P as Pipeline
    participant R as Registro local
    participant ML as MLflow
    participant API as API
    AF->>P: pipeline (ingest → … → evaluate)
    P->>R: register(models/)
    R-->>R: ¿WAPE mejora al champion?
    R->>ML: corrida + versión (+ alias champion)
    AF->>API: POST /model/reload (X-API-Key)
    API->>R: carga champion_dir()
```

## 6. Resultados y experimentos

### Datos sintéticos (este repositorio)

`python main.py seed` · 25 regiones × 4 niveles · ene 2017 – dic 2025 (dic incompleto, se
descarta) · test jun–nov 2025 (600 filas).

| Modelo | WAPE | MAPE | MAE | R² |
|---|---:|---:|---:|---:|
| Baseline naive | 7,10 % | | | |
| Baseline seasonal naive | 10,73 % | | | |
| **XGBoost (champion)** | **6,53 %** | 45,4 % | 1 312 | 0,985 |
| XGBoost + `log1p` | 8,13 % | 10,3 % | 1 634 | 0,975 |
| XGBoost + Optuna (30 trials) | 6,77 % | 40,7 % | 1 360 | 0,982 |
| Random Forest | 6,16 % | 10,2 % | 1 239 | 0,988 |

Lectura:

- XGBoost mejora en un 8 % al mejor baseline en WAPE.
- El MAPE de 45 % no es del modelo en general: viene de las series del nivel 0, que son
  ínfimas (decenas de atenciones). Por eso WAPE es la métrica principal, y el nivel 0 no se
  publica.
- `log1p` iguala el peso de las series chicas y grandes: baja el MAPE pero empeora el WAPE,
  como con los datos reales.
- Optuna bajó el WAPE de la validación cruzada (5,89 %), pero no el del test. Con 3 folds de
  6 meses, la búsqueda se ajusta al ruido de esos meses. La regla champion/challenger lo
  frenó: la versión optimizada quedó como challenger.
- Random Forest gana en estos datos sintéticos. En los reales ganó XGBoost; por eso el
  algoritmo es configurable. Con datos reales conviene volver a comparar.

En el generador, cada serie tiene un desvío AR(1) persistente (φ = 0,8). Con ruido
independiente mes a mes, el seasonal naive era casi óptimo y ningún modelo lo superaba. Las
series reales tienen persistencia, que es lo que aprovechan los lags cortos.

### Datos reales (proyecto de referencia)

Test jul–dic 2025: XGBoost WAPE **4,85 %** frente a 6,44 % del mejor baseline (~25 % menos
error), R² 0,991.

Experimentos descartados con datos reales:

| Experimento | Resultado | Decisión |
|---|---|---|
| `log1p` del objetivo | WAPE de 4,8 % a 8,8 % | Opción `target_transform`, en `none` |
| Excluir el nivel 0 del entrenamiento | Empeora los niveles I/II/III | Se entrena, no se publica |
| MAPE como métrica principal | 54 % global, dominado por 15 series ínfimas | WAPE |

## 7. Lecciones aplicadas

| Problema | Solución en el proyecto |
|---|---|
| ~75 M de filas no caben en pandas | Proyección + pre-agregación por archivo |
| Columnas Silver en texto | Conversión explícita; los inválidos se cuentan en el reporte de ingesta |
| ÁNCASH / ANCASH | `strip_accents` antes de agrupar; los duplicados se quitan **antes** de normalizar para no confundir variantes con el mismo conteo |
| Último mes incompleto | Se descarta si su total es < 60 % de la mediana de los 12 meses previos |
| MLflow 2.x no arranca con SQLAlchemy 2.1 | `sqlalchemy>=2.0,<2.1` |
| pyarrow sin ruedas para Python 3.14 con MLflow 2.x | Desarrollo en 3.12 (imagen Docker también) |
| Puerto 8000 ocupado en el servidor | API en el 8010 del host (`API_PORT`) |
| Healthcheck dependiente del puerto publicado | `docker compose exec -T api curl …` dentro del contenedor |
| Carpetas montadas con dueño distinto del contenedor | `APP_UID` como argumento de build (1001 en el VPS) |
| Drift permanente por la tendencia | Referencia de 24 meses, no toda la historia |
