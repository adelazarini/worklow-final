"""Testes unitários do hash de dados e idempotência de treino no MLflow."""
from __future__ import annotations

import datetime as dt
import unittest
from types import SimpleNamespace

import pandas as pd

from src.config import MODEL_FEATURES, TARGET_COLUMN
from src.train import _compute_training_hash, _find_existing_training


def _sample_features_df() -> pd.DataFrame:
    rows = [
        {
            "customer_id": 1,
            "reference_date": dt.date(2026, 12, 15),
            "limit_bal": 50_000.0,
            "age": 32,
            "sex": 2,
            "education": 2,
            "marriage": 1,
            "pay_1": 0,
            "pay_2": 0,
            "pay_3": 0,
            "pay_4": 0,
            "pay_5": 0,
            "pay_6": 0,
            "utilization_m1": 0.4,
            "avg_utilization_6m": 0.35,
            "max_delay_6m": 0,
            "latest_delay_m1": 0,
            "delinquent_months_6m": 0,
            "total_bill_6m": 100_000.0,
            "total_pay_6m": 20_000.0,
            "payment_ratio_6m": 0.2,
            "bill_trend_m1_m6": 0.1,
            TARGET_COLUMN: 0,
        },
        {
            "customer_id": 2,
            "reference_date": dt.date(2026, 12, 15),
            "limit_bal": 80_000.0,
            "age": 41,
            "sex": 1,
            "education": 1,
            "marriage": 2,
            "pay_1": 2,
            "pay_2": 1,
            "pay_3": 0,
            "pay_4": 0,
            "pay_5": 0,
            "pay_6": 0,
            "utilization_m1": 0.8,
            "avg_utilization_6m": 0.75,
            "max_delay_6m": 2,
            "latest_delay_m1": 2,
            "delinquent_months_6m": 2,
            "total_bill_6m": 300_000.0,
            "total_pay_6m": 15_000.0,
            "payment_ratio_6m": 0.05,
            "bill_trend_m1_m6": 0.25,
            TARGET_COLUMN: 1,
        },
    ]
    return pd.DataFrame(rows)[["customer_id", "reference_date", *MODEL_FEATURES, TARGET_COLUMN]]


class _FakeClient:
    def __init__(self, versions):
        self._versions = versions

    def search_model_versions(self, _filter: str):
        return self._versions


class TrainIdempotencyTests(unittest.TestCase):
    def test_training_hash_is_order_independent_and_sensitive_to_changes(self):
        df = _sample_features_df()
        shuffled = df.iloc[::-1].reset_index(drop=True)
        # Equivalente como string ISO vinda de outras fontes também deve gerar o mesmo hash
        as_str = df.copy()
        as_str["reference_date"] = as_str["reference_date"].astype(str)

        h1 = _compute_training_hash(df)
        h2 = _compute_training_hash(shuffled)
        h3 = _compute_training_hash(as_str)
        self.assertEqual(h1, h2)
        self.assertEqual(h1, h3)
        self.assertEqual(len(h1), 16)

        modified = df.copy()
        modified.loc[0, "limit_bal"] = 55_000.0
        self.assertNotEqual(h1, _compute_training_hash(modified))

    def test_find_existing_training_rejects_mismatched_hash_for_same_size(self):
        mv_other_hash = SimpleNamespace(
            version="3",
            tags={
                "training_reference_date": "2026-12-15",
                "training_rows": "2",
                "training_data_hash": "0000000000000000",
            },
        )
        mv_exact = SimpleNamespace(
            version="4",
            tags={
                "training_reference_date": "2026-12-15",
                "training_rows": "2",
                "training_data_hash": "abcdef1234567890",
            },
        )
        client = _FakeClient([mv_other_hash, mv_exact])

        self.assertIsNone(_find_existing_training(client, "2026-12-15", 2, data_hash="ffffffffffffffff"))
        found = _find_existing_training(client, "2026-12-15", 2, data_hash="abcdef1234567890")
        self.assertEqual(found.version, "4")

    def test_find_existing_training_keeps_backwards_compatibility_without_hash_tag(self):
        mv_legacy = SimpleNamespace(
            version="1",
            tags={"training_reference_date": "2026-12-15", "training_rows": "3000"},
        )
        client = _FakeClient([mv_legacy])
        found = _find_existing_training(client, "2026-12-15", 3000, data_hash="1234567890abcdef")
        self.assertEqual(found.version, "1")


if __name__ == "__main__":
    unittest.main()
