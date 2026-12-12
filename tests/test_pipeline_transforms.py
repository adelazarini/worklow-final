"""Testes unitários das transformações Bronze, Silver e Feature Engineering."""
from __future__ import annotations

import datetime as dt
import unittest
from pathlib import Path

import pandas as pd

from src.config import RAW_CSV_PATH
from src.features import compute_customer_features, prepare_model_features
from src.ingest import extract_daily_batch, resolve_batch_slot
from src.silver import clean_credit_applications


def _sample_bronze_df() -> pd.DataFrame:
    base = {
        "customer_id": 101,
        "reference_date": dt.date(2026, 12, 12),
        "batch_slot": 1,
        "limit_bal": 100_000.0,
        "sex": 2,
        "education": 5,  # código anômalo -> deve virar 4
        "marriage": 0,   # código anômalo -> deve virar 3
        "age": 30,
        "pay_1": 0,
        "pay_2": -1,
        "pay_3": 2,
        "pay_4": 0,
        "pay_5": -2,
        "pay_6": 0,
        "bill_amt1": 50_000.0,
        "bill_amt2": 40_000.0,
        "bill_amt3": 30_000.0,
        "bill_amt4": 20_000.0,
        "bill_amt5": 10_000.0,
        "bill_amt6": 10_000.0,
        "pay_amt1": 10_000.0,
        "pay_amt2": 10_000.0,
        "pay_amt3": 10_000.0,
        "pay_amt4": 5_000.0,
        "pay_amt5": 5_000.0,
        "pay_amt6": 5_000.0,
        "default_payment_next_month": 0,
        "ingested_at": pd.Timestamp("2026-12-12T10:00:00Z"),
    }
    dup_newer = {**base, "limit_bal": 120_000.0, "ingested_at": pd.Timestamp("2026-12-12T12:00:00Z")}
    invalid_age = {**base, "customer_id": 102, "age": 16}
    return pd.DataFrame([base, dup_newer, invalid_age])


class PipelineTransformTests(unittest.TestCase):
    def test_silver_deduplicates_normalizes_and_filters_invalid(self):
        cleaned = clean_credit_applications(_sample_bronze_df())
        self.assertEqual(len(cleaned), 1)
        row = cleaned.iloc[0]
        self.assertEqual(row["customer_id"], 101)
        self.assertEqual(row["limit_bal"], 120_000.0)
        self.assertEqual(row["education"], 4)
        self.assertEqual(row["education_label"], "others")
        self.assertEqual(row["marriage"], 3)
        self.assertEqual(row["marriage_label"], "others")
        self.assertIn("normalized_education", row["data_quality_notes"])
        self.assertIn("normalized_marriage", row["data_quality_notes"])

    def test_feature_engineering_calculations(self):
        silver_df = clean_credit_applications(_sample_bronze_df())
        features = compute_customer_features(silver_df)
        self.assertEqual(len(features), 1)
        row = features.iloc[0]
        self.assertAlmostEqual(row["utilization_m1"], 50_000.0 / 120_000.0, places=4)
        self.assertEqual(row["max_delay_6m"], 2)
        self.assertEqual(row["latest_delay_m1"], 0)
        self.assertEqual(row["delinquent_months_6m"], 1)
        self.assertEqual(row["total_bill_6m"], 160_000.0)
        self.assertEqual(row["total_pay_6m"], 45_000.0)
        self.assertAlmostEqual(row["payment_ratio_6m"], 45_000.0 / 160_000.0, places=4)

        X = prepare_model_features(features)
        self.assertEqual(X.shape[0], 1)
        self.assertEqual(str(X["sex"].dtype), "int64")

    def test_csv_partitions_cover_all_30k_customers_without_overlap(self):
        csv_path = Path(RAW_CSV_PATH)
        self.assertTrue(csv_path.exists())
        seen_ids: set[int] = set()
        for slot in range(10):
            batch_df, resolved = extract_daily_batch(csv_path, "2026-12-12", override_slot=slot)
            self.assertEqual(resolved, slot)
            self.assertEqual(len(batch_df), 3000)
            seen_ids.update(batch_df["customer_id"].tolist())
        self.assertEqual(len(seen_ids), 30_000)

    def test_resolve_batch_slot_changes_by_date(self):
        s1 = resolve_batch_slot("2026-12-12")
        s2 = resolve_batch_slot("2026-12-13")
        self.assertNotEqual(s1, s2)
        self.assertEqual(s1, resolve_batch_slot("2026-12-12"))


if __name__ == "__main__":
    unittest.main()
