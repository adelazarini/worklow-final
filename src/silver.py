"""Camada Silver: limpeza, padronização de categorias, tipagem e deduplicação."""
from __future__ import annotations

import logging

import pandas as pd

from src.db import get_engine, read_sql_df, upsert_dataframe

log = logging.getLogger(__name__)

SEX_LABELS = {1: "male", 2: "female"}
EDUCATION_LABELS = {
    1: "graduate_school",
    2: "university",
    3: "high_school",
    4: "others",
}
MARRIAGE_LABELS = {
    1: "married",
    2: "single",
    3: "others",
}

INT_COLUMNS = [
    "customer_id",
    "batch_slot",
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
    "default_payment_next_month",
]

FLOAT_COLUMNS = [
    "limit_bal",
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
]


def clean_credit_applications(bronze_df: pd.DataFrame) -> pd.DataFrame:
    """Aplica regras de qualidade da camada Silver em registros vindos da Bronze.

    - Deduplica por (customer_id, reference_date) preservando o registro mais recente.
    - Filtra registros estruturalmente inválidos (limit_bal <= 0 ou age < 18).
    - Normaliza códigos não documentados do dataset UCI:
      * education in {0, 5, 6} -> 4 (others)
      * marriage == 0 -> 3 (others)
    - Adiciona rótulos descritivos e trilha de notas de qualidade.
    """
    if bronze_df.empty:
        return bronze_df.copy()

    df = bronze_df.copy()
    if "ingested_at" in df.columns:
        df = df.sort_values("ingested_at").drop_duplicates(
            subset=["customer_id", "reference_date"], keep="last"
        )
    else:
        df = df.drop_duplicates(subset=["customer_id", "reference_date"], keep="last")

    for col in INT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    for col in FLOAT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    valid_mask = (
        df["customer_id"].notna()
        & (df["limit_bal"] > 0)
        & (df["age"] >= 18)
        & (df["age"] <= 100)
        & df["default_payment_next_month"].isin([0, 1])
    )
    dropped = int((~valid_mask).sum())
    if dropped:
        log.warning("Silver descartou %d registros inválidos.", dropped)
    df = df.loc[valid_mask].copy()

    for col in INT_COLUMNS:
        df[col] = df[col].astype(int)

    edu_anom = ~df["education"].isin([1, 2, 3, 4])
    mar_anom = ~df["marriage"].isin([1, 2, 3])
    neg_bill = df["bill_amt1"] < 0

    df["education"] = df["education"].where(~edu_anom, 4)
    df["marriage"] = df["marriage"].where(~mar_anom, 3)

    df["sex_label"] = df["sex"].map(SEX_LABELS).fillna("unknown")
    df["education_label"] = df["education"].map(EDUCATION_LABELS).fillna("others")
    df["marriage_label"] = df["marriage"].map(MARRIAGE_LABELS).fillna("others")

    notes = []
    for e_flag, m_flag, b_flag in zip(edu_anom, mar_anom, neg_bill):
        row_notes = []
        if e_flag:
            row_notes.append("normalized_education")
        if m_flag:
            row_notes.append("normalized_marriage")
        if b_flag:
            row_notes.append("negative_bill_credit_balance")
        notes.append(",".join(row_notes) if row_notes else "ok")
    df["data_quality_notes"] = notes

    ordered_cols = [
        "customer_id",
        "reference_date",
        "batch_slot",
        "limit_bal",
        "sex",
        "sex_label",
        "education",
        "education_label",
        "marriage",
        "marriage_label",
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
        "data_quality_notes",
    ]
    return df[ordered_cols].reset_index(drop=True)


def transform_silver(reference_date: str, *, db_uri: str | None = None) -> dict:
    """Lê lote da Bronze para reference_date, limpa e grava na Silver."""
    engine = get_engine(db_uri)
    bronze_df = read_sql_df(
        engine,
        """
        SELECT *
        FROM bronze.credit_applications
        WHERE reference_date = :reference_date
        """,
        params={"reference_date": reference_date},
    )
    if bronze_df.empty:
        raise ValueError(f"Nenhum dado na camada Bronze para reference_date={reference_date}")

    silver_df = clean_credit_applications(bronze_df)
    rows_written = upsert_dataframe(
        engine=engine,
        df=silver_df,
        schema="silver",
        table_name="credit_applications",
        conflict_cols=["customer_id", "reference_date"],
    )

    normalized_edu = int(silver_df["data_quality_notes"].str.contains("normalized_education").sum())
    normalized_mar = int(silver_df["data_quality_notes"].str.contains("normalized_marriage").sum())
    return {
        "reference_date": reference_date,
        "rows_silver": rows_written,
        "normalized_education": normalized_edu,
        "normalized_marriage": normalized_mar,
    }
