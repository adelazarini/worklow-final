"""Utilitários de conexão, UPSERT idempotente e auditoria no PostgreSQL."""
from __future__ import annotations

import logging
from typing import Iterable, Sequence

import pandas as pd
from sqlalchemy import MetaData, Table, create_engine, func, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine

from src.config import CREDIT_DB_URI

log = logging.getLogger(__name__)


def get_engine(db_uri: str | None = None) -> Engine:
    """Cria uma Engine SQLAlchemy para o banco de crédito."""
    return create_engine(db_uri or CREDIT_DB_URI, pool_pre_ping=True, future=True)


def _df_to_python_records(df: pd.DataFrame) -> list[dict]:
    """Converte DataFrame em lista de dicts com tipos Python nativos (sem NaN/numpy)."""
    clean_df = df.copy()
    records = clean_df.to_dict(orient="records")
    normalized: list[dict] = []
    for row in records:
        clean_row = {}
        for key, value in row.items():
            if pd.isna(value):
                clean_row[key] = None
            elif isinstance(value, pd.Timestamp):
                clean_row[key] = value.to_pydatetime()
            elif hasattr(value, "item"):
                clean_row[key] = value.item()
            else:
                clean_row[key] = value
        normalized.append(clean_row)
    return normalized


def upsert_dataframe(
    engine: Engine,
    df: pd.DataFrame,
    schema: str,
    table_name: str,
    conflict_cols: Sequence[str],
    chunk_size: int = 500,
) -> int:
    """Executa UPSERT idempotente (INSERT ... ON CONFLICT DO UPDATE) em lotes.

    Garante que re-executar uma data de referência não crie duplicidades.
    """
    if df.empty:
        log.warning("DataFrame vazio ao fazer upsert em %s.%s.", schema, table_name)
        return 0

    metadata = MetaData()
    table = Table(table_name, metadata, schema=schema, autoload_with=engine)

    df_cols = set(df.columns)
    conflict_set = set(conflict_cols)
    update_cols = [
        col.name
        for col in table.columns
        if col.name in df_cols and col.name not in conflict_set
    ]

    records = _df_to_python_records(df)
    total_written = 0

    with engine.begin() as conn:
        for start in range(0, len(records), chunk_size):
            chunk = records[start : start + chunk_size]
            stmt = pg_insert(table).values(chunk)
            if update_cols or "updated_at" in table.columns:
                update_mapping = {col: stmt.excluded[col] for col in update_cols}
                # Reexecuções precisam deixar rastro de quando o registro foi reprocessado.
                if "updated_at" in table.columns and "updated_at" not in df_cols:
                    update_mapping["updated_at"] = func.now()
                stmt = stmt.on_conflict_do_update(
                    index_elements=list(conflict_cols),
                    set_=update_mapping,
                )
            else:
                stmt = stmt.on_conflict_do_nothing(index_elements=list(conflict_cols))
            conn.execute(stmt)
            total_written += len(chunk)

    log.info("Upsert concluído em %s.%s: %d registros.", schema, table_name, total_written)
    return total_written


def read_sql_df(engine: Engine, query: str, params: dict | None = None) -> pd.DataFrame:
    """Executa consulta SQL parametrizada e retorna DataFrame."""
    with engine.connect() as conn:
        return pd.read_sql_query(text(query), conn, params=params or {})


def log_audit_event(
    engine: Engine,
    *,
    dag_id: str,
    run_id: str,
    reference_date: str | None,
    task_id: str,
    status: str,
    try_number: int = 1,
    rows_affected: int | None = None,
    details: str | None = None,
) -> None:
    """Registra evento de execução/resiliência em gold.pipeline_audit_log."""
    stmt = text(
        """
        INSERT INTO gold.pipeline_audit_log
            (dag_id, run_id, reference_date, task_id, status, try_number, rows_affected, details)
        VALUES
            (:dag_id, :run_id, :reference_date, :task_id, :status, :try_number, :rows_affected, :details)
        """
    )
    with engine.begin() as conn:
        conn.execute(
            stmt,
            {
                "dag_id": dag_id,
                "run_id": run_id,
                "reference_date": reference_date,
                "task_id": task_id,
                "status": status,
                "try_number": try_number,
                "rows_affected": rows_affected,
                "details": details,
            },
        )


def ensure_columns(df: pd.DataFrame, expected: Iterable[str]) -> None:
    """Valida se todas as colunas obrigatórias existem no DataFrame."""
    missing = sorted(set(expected) - set(df.columns))
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes: {missing}")
