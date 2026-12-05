"""DAGs de sis-mlops. Airflow solo orquesta: cada tarea llama a la CLI del paquete.

- sis_mlops_training: mensual, el día 5 a las 03:00 (Lima), después de la carga a Silver.
- sis_mlops_monitoring: semanal; reentrena si hay drift o degradación.
- sis_mlops_batch_inference: mensual, el día 6, pronóstico de 3 meses con el champion.
"""

from __future__ import annotations

import os
from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT = os.environ.get("SIS_PROJECT_ROOT", "/app")
PYTHON = os.environ.get("SIS_PYTHON", "python")
CLI = f"cd {PROJECT} && {PYTHON} main.py"
START = pendulum.datetime(2026, 1, 1, tz="America/Lima")

default_args = {
    "owner": "sis-mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
    "execution_timeout": timedelta(hours=3),
}


def cli(task_id: str, command: str) -> BashOperator:
    return BashOperator(task_id=task_id, bash_command=f"{CLI} {command}")


with DAG(
    dag_id="sis_mlops_training",
    description="Entrenamiento mensual: ingesta → validación → ... → registro champion/challenger",
    schedule="0 3 5 * *",
    start_date=START,
    catchup=False,
    default_args=default_args,
    tags=["sis-mlops", "entrenamiento"],
) as training:
    ingest = cli("ingest", "ingest")
    validate = cli("validate", "validate")
    preprocess = cli("preprocess", "preprocess")
    eda = cli("eda", "eda")
    features = cli("features", "features")
    train = cli("train", "train")
    evaluate = cli("evaluate", "evaluate")
    register = cli("register", "register")
    ingest >> validate >> preprocess >> [eda, features]
    features >> train >> evaluate >> register

with DAG(
    dag_id="sis_mlops_monitoring",
    description="Monitoreo semanal de drift y degradación (reentrena si corresponde)",
    schedule="0 4 * * 1",
    start_date=START,
    catchup=False,
    default_args=default_args,
    tags=["sis-mlops", "monitoreo"],
) as monitoring:
    cli("monitor", "monitor --refresh --retrain")

with DAG(
    dag_id="sis_mlops_batch_inference",
    description="Pronóstico mensual de 3 meses con el champion",
    schedule="0 6 6 * *",
    start_date=START,
    catchup=False,
    default_args=default_args,
    tags=["sis-mlops", "inferencia"],
) as batch_inference:
    cli("predict", "predict --refresh --horizon 3")
