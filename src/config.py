"""Configurações centrais do pipeline de Scoring e Oferta de Crédito."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CREDIT_DB_URI = os.getenv(
    "CREDIT_DB_URI",
    "postgresql+psycopg2://credit:credit@postgres:5432/credit",
)
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
RAW_CSV_PATH = Path(
    os.getenv(
        "CREDIT_RAW_CSV_PATH",
        str(PROJECT_ROOT / "data" / "raw" / "default_credit_card_clients.csv"),
    )
)

BATCH_SLOTS = 10
MIN_TRAINING_ROWS = 500

MLFLOW_EXPERIMENT_NAME = "credit-default-scoring"
REGISTERED_MODEL_NAME = "credit_default_model"
CHAMPION_ALIAS = "champion"

NUMERIC_FEATURES = [
    "limit_bal",
    "age",
    "pay_1",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
    "utilization_m1",
    "avg_utilization_6m",
    "max_delay_6m",
    "latest_delay_m1",
    "delinquent_months_6m",
    "total_bill_6m",
    "total_pay_6m",
    "payment_ratio_6m",
    "bill_trend_m1_m6",
]

CATEGORICAL_FEATURES = ["sex", "education", "marriage"]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "default_payment_next_month"
