"""Pipeline de Crédito: ingestão -> medalhão -> treino (MLflow) -> ofertas.

ESQUELETO: as tarefas ainda são stubs. Implementar em src/ e chamar daqui.
"""
from __future__ import annotations

import logging
from datetime import timedelta

import pendulum
from airflow.decorators import dag, task

log = logging.getLogger(__name__)


def on_failure_alert(context):
    """Callback de ciclo de vida: ponto para notificar falhas (log/e-mail/Slack)."""
    ti = context["task_instance"]
    log.error("Falha na task %s (dag_run=%s)", ti.task_id, context["run_id"])


default_args = {
    "owner": "credit-team",
    "retries": 3,
    "retry_delay": timedelta(minutes=1),
    "retry_exponential_backoff": True,
    "on_failure_callback": on_failure_alert,
}


@dag(
    dag_id="credit_offer_pipeline",
    description="Scoring de clientes e geração de ofertas de crédito",
    schedule="@daily",
    start_date=pendulum.datetime(2025, 1, 1, tz="America/Sao_Paulo"),
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["credit", "mlflow", "medallion"],
)
def credit_offer_pipeline():
    @task
    def ingest_bronze(ds=None):
        """Ingere dados brutos (clientes, transações, bureau) para bronze.*"""
        log.info("TODO ingest_bronze ds=%s", ds)

    @task
    def transform_silver(ds=None):
        """Limpeza, tipagem e deduplicação: bronze.* -> silver.*"""
        log.info("TODO transform_silver ds=%s", ds)

    @task
    def build_features(ds=None):
        """Feature engineering: silver.* -> gold.features"""
        log.info("TODO build_features ds=%s", ds)

    @task
    def train_models(ds=None):
        """Treina vários modelos, registra runs no MLflow e promove o melhor."""
        log.info("TODO train_models ds=%s", ds)

    @task
    def score_and_offer(ds=None):
        """Pontua clientes e faz UPSERT em gold.credit_offers."""
        log.info("TODO score_and_offer ds=%s", ds)

    (
        ingest_bronze()
        >> transform_silver()
        >> build_features()
        >> train_models()
        >> score_and_offer()
    )


credit_offer_pipeline()
