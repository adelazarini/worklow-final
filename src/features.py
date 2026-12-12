"""Camada Gold (Features): engenharia de atributos bancários para risco de crédito."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES
from src.db import get_engine, read_sql_df, upsert_dataframe

log = logging.getLogger(__name__)

BILL_COLS = [f"bill_amt{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"pay_amt{i}" for i in range(1, 7)]
PAY_STATUS_COLS = [f"pay_{i}" for i in range(1, 7)]


def compute_customer_features(silver_df: pd.DataFrame) -> pd.DataFrame:
    """Calcula atributos comportamentais de utilização, pagamento e atraso (6 meses)."""
    if silver_df.empty:
        return silver_df.copy()

    df = silver_df.copy()
    limit_safe = df["limit_bal"].clip(lower=1.0)

    # Utilização de limite (faturas negativas representam saldo credor -> 0 de uso)
    positive_bills = df[BILL_COLS].clip(lower=0.0)
    monthly_util = positive_bills.div(limit_safe, axis=0)
    utilization_m1 = monthly_util["bill_amt1"].clip(upper=5.0)
    avg_utilization_6m = monthly_util.mean(axis=1).clip(upper=5.0)

    # Histórico de atrasos (códigos <= 0 significam em dia ou sem fatura -> 0 meses)
    delays = df[PAY_STATUS_COLS].clip(lower=0)
    max_delay_6m = delays.max(axis=1).astype(int)
    latest_delay_m1 = delays["pay_1"].astype(int)
    delinquent_months_6m = (delays > 0).sum(axis=1).astype(int)

    # Capacidade de pagamento e tendência de dívida
    total_bill_6m = positive_bills.sum(axis=1)
    total_pay_6m = df[PAY_AMT_COLS].clip(lower=0.0).sum(axis=1)
    payment_ratio_6m = np.where(
        total_bill_6m > 0,
        (total_pay_6m / total_bill_6m).clip(0.0, 5.0),
        1.0,
    )
    bill_trend_m1_m6 = ((df["bill_amt1"] - df["bill_amt6"]) / limit_safe).clip(-5.0, 5.0)

    features_df = pd.DataFrame(
        {
            "customer_id": df["customer_id"].astype(int),
            "reference_date": df["reference_date"],
            "limit_bal": df["limit_bal"].astype(float),
            "age": df["age"].astype(int),
            "sex": df["sex"].astype(int),
            "education": df["education"].astype(int),
            "marriage": df["marriage"].astype(int),
            "pay_1": df["pay_1"].astype(int),
            "pay_2": df["pay_2"].astype(int),
            "pay_3": df["pay_3"].astype(int),
            "pay_4": df["pay_4"].astype(int),
            "pay_5": df["pay_5"].astype(int),
            "pay_6": df["pay_6"].astype(int),
            "utilization_m1": utilization_m1.round(4),
            "avg_utilization_6m": avg_utilization_6m.round(4),
            "max_delay_6m": max_delay_6m,
            "latest_delay_m1": latest_delay_m1,
            "delinquent_months_6m": delinquent_months_6m,
            "total_bill_6m": total_bill_6m.round(2),
            "total_pay_6m": total_pay_6m.round(2),
            "payment_ratio_6m": pd.Series(payment_ratio_6m, index=df.index).round(4),
            "bill_trend_m1_m6": bill_trend_m1_m6.round(4),
            "default_payment_next_month": df["default_payment_next_month"].astype(int),
        }
    )
    return features_df


def build_features(reference_date: str, *, db_uri: str | None = None) -> dict:
    """Constrói features na tabela gold.customer_features para o lote de reference_date."""
    engine = get_engine(db_uri)
    silver_df = read_sql_df(
        engine,
        """
        SELECT *
        FROM silver.credit_applications
        WHERE reference_date = :reference_date
        """,
        params={"reference_date": reference_date},
    )
    if silver_df.empty:
        raise ValueError(f"Nenhum dado na camada Silver para reference_date={reference_date}")

    features_df = compute_customer_features(silver_df)
    rows_written = upsert_dataframe(
        engine=engine,
        df=features_df,
        schema="gold",
        table_name="customer_features",
        conflict_cols=["customer_id", "reference_date"],
    )
    return {
        "reference_date": reference_date,
        "rows_features": rows_written,
        "mean_utilization_m1": round(float(features_df["utilization_m1"].mean()), 4),
    }


def prepare_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Seleciona e tipa consistentemente as colunas usadas no treino e no scoring."""
    X = df[MODEL_FEATURES].copy()
    for col in NUMERIC_FEATURES:
        X[col] = X[col].astype(float)
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype(int)
    return X
