"""Testes de integridade da DAG Airflow, TaskGroups e resolução de conexão."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

AIRFLOW_AVAILABLE = importlib.util.find_spec("airflow") is not None
DAGS_DIR = Path(__file__).resolve().parent.parent / "dags"


@unittest.skipUnless(AIRFLOW_AVAILABLE, "Apache Airflow disponível apenas no container/ambiente Airflow.")
class DagIntegrityTests(unittest.TestCase):
    def test_dag_loads_without_import_errors_and_preserves_topology(self):
        from airflow.models import DagBag

        dagbag = DagBag(dag_folder=str(DAGS_DIR), include_examples=False)
        self.assertEqual(dagbag.import_errors, {})
        self.assertIn("credit_offer_pipeline", dagbag.dags)

        dag = dagbag.dags["credit_offer_pipeline"]
        self.assertEqual(dag.schedule_interval, "@daily")
        self.assertFalse(dag.catchup)
        self.assertEqual(dag.timezone.name, "America/Sao_Paulo")
        self.assertEqual(dag.default_args["retries"], 3)
        self.assertTrue(dag.default_args["retry_exponential_backoff"])
        self.assertIsNotNone(dag.default_args.get("on_retry_callback"))
        self.assertIsNotNone(dag.default_args.get("on_failure_callback"))

        self.assertIn("medallion_etl", dag.task_group.children)
        self.assertIn("mlops_credito", dag.task_group.children)

        expected_order = [
            "ingest_bronze",
            "transform_silver",
            "build_features",
            "train_models",
            "score_and_offer",
            "validate_outputs",
        ]
        self.assertEqual([t.task_id for t in dag.topological_sort()], expected_order)

    def test_resolve_credit_db_uri_from_airflow_connection_with_special_chars(self):
        from sqlalchemy.engine import make_url
        from dags.credit_offer_pipeline import _resolve_credit_db_uri

        fake_conn = SimpleNamespace(
            login="credit",
            password="p@ss:word^1",
            host="postgres",
            port=5432,
            schema="credit",
        )
        with patch("airflow.hooks.base.BaseHook.get_connection", return_value=fake_conn):
            uri = _resolve_credit_db_uri()

        self.assertIsNotNone(uri)
        parsed = make_url(uri)
        self.assertEqual(parsed.drivername, "postgresql+psycopg2")
        self.assertEqual(parsed.username, "credit")
        self.assertEqual(parsed.password, "p@ss:word^1")
        self.assertEqual(parsed.host, "postgres")
        self.assertEqual(parsed.port, 5432)
        self.assertEqual(parsed.database, "credit")

    def test_resolve_credit_db_uri_falls_back_to_none_when_connection_missing(self):
        from dags.credit_offer_pipeline import _resolve_credit_db_uri

        with patch(
            "airflow.hooks.base.BaseHook.get_connection",
            side_effect=RuntimeError("connection not found"),
        ):
            self.assertIsNone(_resolve_credit_db_uri())


if __name__ == "__main__":
    unittest.main()
