"""Scoring em lote e consolidação executiva das ofertas de crédito."""
from __future__ import annotations

import logging
from datetime import date

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

from src.config import (
    CHAMPION_ALIAS,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
)
from src.credit_policy import evaluate_credit_offer
from src.db import get_engine, read_sql_df, upsert_dataframe
from src.features import prepare_model_features

log = logging.getLogger(__name__)


def score_and_generate_offers(
    reference_date: str,
    *,
    db_uri: str | None = None,
    tracking_uri: str | None = None,
) -> dict:
    """Carrega modelo @champion do MLflow, gera ofertas e persiste via UPSERT."""
    resolved_tracking_uri = tracking_uri or MLFLOW_TRACKING_URI
    mlflow.set_tracking_uri(resolved_tracking_uri)
    client = MlflowClient(tracking_uri=resolved_tracking_uri)

    champion_mv = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME, CHAMPION_ALIAS
    )
    model_uri = f"models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}"
    model = mlflow.sklearn.load_model(model_uri)

    engine = get_engine(db_uri)
    features_df = read_sql_df(
        engine,
        """
        SELECT f.*, s.batch_slot
        FROM gold.customer_features f
        JOIN silver.credit_applications s
          ON s.customer_id = f.customer_id
         AND s.reference_date = f.reference_date
        WHERE f.reference_date = :reference_date
        ORDER BY f.customer_id ASC
        """,
        params={"reference_date": reference_date},
    )
    if features_df.empty:
        raise ValueError(f"Sem features para pontuar em reference_date={reference_date}")

    X = prepare_model_features(features_df)

    pd_scores = model.predict_proba(X)[:, 1]
    batch_slot = int(features_df["batch_slot"].iloc[0])

    offers = []
    for row, pd_val in zip(features_df.itertuples(index=False), pd_scores):
        decision = evaluate_credit_offer(
            pd_score=float(pd_val),
            current_limit=float(row.limit_bal),
            latest_delay_m1=int(row.latest_delay_m1),
        )
        offers.append(
            {
                "customer_id": int(row.customer_id),
                "reference_date": row.reference_date,
                "pd_score": decision.pd_score,
                "credit_score": decision.credit_score,
                "risk_band": decision.risk_band,
                "offer_status": decision.offer_status,
                "current_limit": decision.current_limit,
                "approved_limit": decision.approved_limit,
                "interest_rate": decision.interest_rate,
                "policy_reason": decision.policy_reason,
                "model_name": REGISTERED_MODEL_NAME,
                "model_version": str(champion_mv.version),
                "mlflow_run_id": champion_mv.run_id,
            }
        )

    offers_df = pd.DataFrame(offers)
    rows_written = upsert_dataframe(
        engine=engine,
        df=offers_df,
        schema="gold",
        table_name="credit_offers",
        conflict_cols=["customer_id", "reference_date"],
    )

    approved_count = int((offers_df["offer_status"] == "APPROVED").sum())
    restricted_count = int((offers_df["offer_status"] == "APPROVED_WITH_RESTRICTION").sum())
    rejected_count = int((offers_df["offer_status"] == "REJECTED").sum())
    total_customers = len(offers_df)
    approval_rate = round((approved_count + restricted_count) / total_customers, 4)

    summary_df = pd.DataFrame(
        [
            {
                "reference_date": date.fromisoformat(reference_date),
                "batch_slot": batch_slot,
                "total_customers": total_customers,
                "approved_count": approved_count,
                "restricted_count": restricted_count,
                "rejected_count": rejected_count,
                "approval_rate": approval_rate,
                "avg_credit_score": round(float(offers_df["credit_score"].mean()), 2),
                "total_current_limit": round(float(offers_df["current_limit"].sum()), 2),
                "total_approved_limit": round(float(offers_df["approved_limit"].sum()), 2),
                "model_name": REGISTERED_MODEL_NAME,
                "model_version": str(champion_mv.version),
            }
        ]
    )
    upsert_dataframe(
        engine=engine,
        df=summary_df,
        schema="gold",
        table_name="offer_batch_summary",
        conflict_cols=["reference_date"],
    )

    log.info(
        "Ofertas geradas para ds=%s (modelo v%s): total=%d, aprovadas=%d, restritas=%d, negadas=%d",
        reference_date,
        champion_mv.version,
        total_customers,
        approved_count,
        restricted_count,
        rejected_count,
    )
    return {
        "reference_date": reference_date,
        "offers_written": rows_written,
        "approved_count": approved_count,
        "restricted_count": restricted_count,
        "rejected_count": rejected_count,
        "approval_rate": approval_rate,
        "model_version": str(champion_mv.version),
    }
