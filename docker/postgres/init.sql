-- Executado apenas na primeira inicialização do Postgres.
CREATE DATABASE airflow;
CREATE DATABASE mlflow;
CREATE DATABASE credit;

\connect credit

-- Arquitetura medalhão
CREATE SCHEMA IF NOT EXISTS bronze;  -- dados brutos
CREATE SCHEMA IF NOT EXISTS silver;  -- limpos, tipados e deduplicados
CREATE SCHEMA IF NOT EXISTS gold;    -- features, scores e ofertas de crédito

-- Ofertas de crédito: PK composta garante idempotência via UPSERT
CREATE TABLE IF NOT EXISTS gold.credit_offers (
    customer_id     BIGINT        NOT NULL,
    reference_date  DATE          NOT NULL,
    score           NUMERIC(6,4),
    risk_band       TEXT,
    approved_limit  NUMERIC(14,2),
    interest_rate   NUMERIC(6,4),
    model_version   TEXT,
    created_at      TIMESTAMPTZ   NOT NULL DEFAULT now(),
    PRIMARY KEY (customer_id, reference_date)
);
