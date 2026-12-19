"""Pipeline de Crédito: Bronze -> Silver -> Gold Features -> Treino MLflow -> Ofertas."""
from __future__ import annotations

import json
import logging
from datetime import timedelta

import pendulum
from airflow.decorators import dag, task
from airflow.models.param import Param
from airflow.utils.task_group import TaskGroup

log = logging.getLogger(__name__)


def _resolve_credit_db_uri() -> str | None:
    """Resolve URI do banco credit via Airflow Connection, com fallback em CREDIT_DB_URI."""
    try:
        from airflow.hooks.base import BaseHook
        from sqlalchemy.engine import URL

        conn = BaseHook.get_connection("credit_db")
        if not conn.host:
            return None
        return URL.create(
            drivername="postgresql+psycopg2",
            username=conn.login,
            password=conn.password,
            host=conn.host,
            port=conn.port or 5432,
            database=conn.schema,
        ).render_as_string(hide_password=False)
    except Exception as exc:
        log.debug("Connection 'credit_db' indisponível (%s); usando CREDIT_DB_URI.", exc)
        return None


def _safe_audit(
    context: dict,
    status: str,
    reference_date: str | None = None,
    rows_affected: int | None = None,
    details: str | None = None,
) -> None:
    """Registra eventos de ciclo de vida sem mascarar exceções da task."""
    try:
        from src.db import get_engine, log_audit_event

        ti = context["task_instance"]
        resolved_date = reference_date or context.get("ds")
        log_audit_event(
            get_engine(_resolve_credit_db_uri()),
            dag_id=ti.dag_id,
            run_id=str(context.get("run_id", "")),
            reference_date=resolved_date,
            task_id=ti.task_id,
            status=status,
            try_number=ti.try_number,
            rows_affected=rows_affected,
            details=details,
        )
    except Exception as exc:
        log.warning("Não foi possível gravar auditoria para %s: %s", status, exc)


def on_failure_alert(context: dict) -> None:
    """Callback de falha definitiva após esgotar todas as tentativas."""
    ti = context["task_instance"]
    exc = context.get("exception")
    log.error(
        "FALHA na task %s (run_id=%s, try=%s): %s",
        ti.task_id,
        context.get("run_id"),
        ti.try_number,
        exc,
    )
    _safe_audit(context, status="FAILED", details=str(exc) if exc else "failed")


def on_retry_alert(context: dict) -> None:
    """Callback acionado quando uma task falha e entra em retry."""
    ti = context["task_instance"]
    exc = context.get("exception")
    log.warning(
        "RETRY agendado para task %s (run_id=%s, tentativa=%s): %s",
        ti.task_id,
        context.get("run_id"),
        ti.try_number,
        exc,
    )
    _safe_audit(context, status="RETRY", details=str(exc) if exc else "retrying")


default_args = {
    "owner": "credit-team",
    "retries": 3,
    "retry_delay": timedelta(seconds=15),
    "retry_exponential_backoff": True,
    "max_retry_delay": timedelta(minutes=2),
    "on_failure_callback": on_failure_alert,
    "on_retry_callback": on_retry_alert,
}


@dag(
    dag_id="credit_offer_pipeline",
    description="Pipeline Medalhão + MLflow para score de inadimplência e oferta de crédito bancário",
    schedule="@daily",
    start_date=pendulum.datetime(2025, 1, 1, tz="America/Sao_Paulo"),
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    params={
        "simulate_transient_failure": Param(
            False,
            type="boolean",
            description="Se verdadeiro, força falha transiente na 1ª tentativa da ingestão Bronze para demonstrar retry.",
        ),
        "batch_slot": Param(
            None,
            type=["null", "integer"],
            minimum=0,
            maximum=9,
            description="Lote diário opcional (0..9). Quando nulo, é derivado automaticamente da data (ds).",
        ),
    },
    tags=["credit", "mlflow", "medallion", "banking"],
)
def credit_offer_pipeline():
    @task
    def ingest_bronze(ds: str | None = None, **context) -> dict:
        """Ingere lote diário do CSV UCI para bronze.credit_applications."""
        from src.ingest import ingest_bronze as run_ingest

        params = context.get("params", {})
        ti = context["task_instance"]
        result = run_ingest(
            reference_date=ds,
            override_slot=params.get("batch_slot"),
            simulate_transient_failure=bool(params.get("simulate_transient_failure", False)),
            try_number=ti.try_number,
            db_uri=_resolve_credit_db_uri(),
        )
        _safe_audit(
            context,
            status="SUCCESS",
            reference_date=ds,
            rows_affected=result["rows_ingested"],
            details=json.dumps(result),
        )
        return result

    @task
    def transform_silver(_bronze_meta: dict, ds: str | None = None, **context) -> dict:
        """Limpa, normaliza categorias inválidas, tipa e deduplica para silver.credit_applications."""
        from src.silver import transform_silver as run_silver

        result = run_silver(reference_date=ds, db_uri=_resolve_credit_db_uri())
        _safe_audit(
            context,
            status="SUCCESS",
            reference_date=ds,
            rows_affected=result["rows_silver"],
            details=json.dumps(result),
        )
        return result

    @task
    def build_features(_silver_meta: dict, ds: str | None = None, **context) -> dict:
        """Calcula features comportamentais de crédito em gold.customer_features."""
        from src.features import build_features as run_features

        result = run_features(reference_date=ds, db_uri=_resolve_credit_db_uri())
        _safe_audit(
            context,
            status="SUCCESS",
            reference_date=ds,
            rows_affected=result["rows_features"],
            details=json.dumps(result),
        )
        return result

    @task
    def train_models(_features_meta: dict, ds: str | None = None, **context) -> dict:
        """Treina 3 modelos no MLflow, compara métricas e atualiza o alias @champion."""
        from src.train import train_and_register_models

        result = train_and_register_models(reference_date=ds, db_uri=_resolve_credit_db_uri())
        _safe_audit(
            context,
            status="SUCCESS",
            reference_date=ds,
            rows_affected=result["total_training_customers"],
            details=json.dumps(result),
        )
        return result

    @task
    def score_and_offer(_train_meta: dict, ds: str | None = None, **context) -> dict:
        """Carrega modelo @champion, gera score/ofertas e grava em gold.credit_offers."""
        from src.scoring import score_and_generate_offers

        result = score_and_generate_offers(reference_date=ds, db_uri=_resolve_credit_db_uri())
        _safe_audit(
            context,
            status="SUCCESS",
            reference_date=ds,
            rows_affected=result["offers_written"],
            details=json.dumps(result),
        )
        return result

    @task
    def validate_outputs(offer_meta: dict, ds: str | None = None, **context) -> dict:
        """Valida consistência entre camadas e ausência de duplicidades para o lote ds."""
        from src.db import get_engine, read_sql_df

        engine = get_engine(_resolve_credit_db_uri())
        counts_df = read_sql_df(
            engine,
            """
            SELECT
                (SELECT COUNT(*) FROM bronze.credit_applications WHERE reference_date = :ds) AS bronze_cnt,
                (SELECT COUNT(*) FROM silver.credit_applications WHERE reference_date = :ds) AS silver_cnt,
                (SELECT COUNT(*) FROM gold.customer_features  WHERE reference_date = :ds) AS features_cnt,
                (SELECT COUNT(*) FROM gold.credit_offers      WHERE reference_date = :ds) AS offers_cnt,
                (SELECT COUNT(DISTINCT customer_id) FROM gold.credit_offers WHERE reference_date = :ds) AS unique_offers_cnt
            """,
            params={"ds": ds},
        )
        row = counts_df.iloc[0].to_dict()
        row = {k: int(v) for k, v in row.items()}

        if row["offers_cnt"] == 0:
            raise ValueError(f"Nenhuma oferta gerada para reference_date={ds}")
        if row["offers_cnt"] != row["unique_offers_cnt"]:
            raise ValueError(f"Duplicidade detectada em gold.credit_offers para ds={ds}: {row}")
        if not (row["bronze_cnt"] >= row["silver_cnt"] == row["features_cnt"] == row["offers_cnt"]):
            raise ValueError(f"Inconsistência de contagem entre camadas para ds={ds}: {row}")

        summary = {"reference_date": ds, **row, **offer_meta}
        _safe_audit(
            context,
            status="SUCCESS",
            reference_date=ds,
            rows_affected=row["offers_cnt"],
            details=json.dumps(summary),
        )
        log.info("Validação final OK para ds=%s: %s", ds, summary)
        return summary

    with TaskGroup(
        group_id="medallion_etl",
        tooltip="Camadas Medalhão: Bronze, Silver e Gold Features",
        prefix_group_id=False,
        ui_color="#0D6E6E",
        ui_fgcolor="#FFFFFF",
    ):
        bronze_meta = ingest_bronze()
        silver_meta = transform_silver(bronze_meta)
        features_meta = build_features(silver_meta)

    with TaskGroup(
        group_id="mlops_credito",
        tooltip="Treino no MLflow, Scoring e Gate de Qualidade",
        prefix_group_id=False,
        ui_color="#0D2D4E",
        ui_fgcolor="#FFFFFF",
    ):
        train_meta = train_models(features_meta)
        offer_meta = score_and_offer(train_meta)
        validate_outputs(offer_meta)


credit_offer_pipeline()
