"""Camada Bronze: ingestão incremental e idempotente de lotes diários."""
from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import pandas as pd

from src.config import BATCH_SLOTS, RAW_CSV_PATH
from src.db import ensure_columns, get_engine, upsert_dataframe

log = logging.getLogger(__name__)

RAW_COLUMNS = [
    "customer_id",
    "limit_bal",
    "sex",
    "education",
    "marriage",
    "age",
    "pay_1",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
    "bill_amt1",
    "bill_amt2",
    "bill_amt3",
    "bill_amt4",
    "bill_amt5",
    "bill_amt6",
    "pay_amt1",
    "pay_amt2",
    "pay_amt3",
    "pay_amt4",
    "pay_amt5",
    "pay_amt6",
    "default_payment_next_month",
]


def resolve_batch_slot(reference_date: str, override_slot: int | None = None) -> int:
    """Mapeia a data de execução (YYYY-MM-DD) para um lote determinístico 0..9."""
    if override_slot is not None:
        return int(override_slot) % BATCH_SLOTS
    parsed = date.fromisoformat(reference_date)
    return parsed.toordinal() % BATCH_SLOTS


def extract_daily_batch(
    csv_path: Path,
    reference_date: str,
    override_slot: int | None = None,
) -> tuple[pd.DataFrame, int]:
    """Lê o CSV público da UCI e seleciona o lote diário correspondente à data."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Arquivo de dados brutos não encontrado: {csv_path}")

    raw_df = pd.read_csv(csv_path)
    ensure_columns(raw_df, RAW_COLUMNS)

    batch_slot = resolve_batch_slot(reference_date, override_slot=override_slot)
    batch_df = raw_df.loc[(raw_df["customer_id"] - 1) % BATCH_SLOTS == batch_slot].copy()
    if batch_df.empty:
        raise ValueError(f"Lote {batch_slot} para {reference_date} retornou 0 linhas.")

    batch_df["reference_date"] = date.fromisoformat(reference_date)
    batch_df["batch_slot"] = batch_slot
    return batch_df, batch_slot


def ingest_bronze(
    reference_date: str,
    *,
    csv_path: Path | None = None,
    override_slot: int | None = None,
    simulate_transient_failure: bool = False,
    try_number: int = 1,
    db_uri: str | None = None,
) -> dict:
    """Ingere lote diário na tabela bronze.credit_applications de forma idempotente."""
    if simulate_transient_failure and try_number == 1:
        raise ConnectionError(
            "Falha transiente simulada na leitura do core bancário/bureau (tentativa 1). "
            "O Airflow executará retry automático."
        )

    source_path = csv_path or RAW_CSV_PATH
    batch_df, batch_slot = extract_daily_batch(
        source_path, reference_date, override_slot=override_slot
    )

    engine = get_engine(db_uri)
    rows_written = upsert_dataframe(
        engine=engine,
        df=batch_df,
        schema="bronze",
        table_name="credit_applications",
        conflict_cols=["customer_id", "reference_date"],
    )

    log.info(
        "Bronze carregada: ds=%s, batch_slot=%d, rows=%d",
        reference_date,
        batch_slot,
        rows_written,
    )
    return {
        "reference_date": reference_date,
        "batch_slot": batch_slot,
        "rows_ingested": rows_written,
    }
