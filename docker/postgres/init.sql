-- Executado automaticamente apenas na primeira inicialização do container Postgres.
CREATE DATABASE airflow;
CREATE DATABASE mlflow;
CREATE DATABASE credit;

\connect credit

-- Arquitetura Medalhão para o pipeline de Oferta de Crédito
CREATE SCHEMA IF NOT EXISTS bronze;  -- Dados brutos ingeridos dos lotes diários
CREATE SCHEMA IF NOT EXISTS silver;  -- Dados limpos, tipados, normalizados e deduplicados
CREATE SCHEMA IF NOT EXISTS gold;    -- Features analíticas, ofertas de crédito e auditoria

-- =============================================================================
-- CAMADA BRONZE: ingestão fiel da fonte (CSV UCI) com rastreabilidade de lote
-- =============================================================================
CREATE TABLE IF NOT EXISTS bronze.credit_applications (
    customer_id                 BIGINT        NOT NULL,
    reference_date              DATE          NOT NULL,
    batch_slot                  SMALLINT      NOT NULL,
    limit_bal                   NUMERIC(14,2) NOT NULL,
    sex                         SMALLINT      NOT NULL,
    education                   SMALLINT      NOT NULL,
    marriage                    SMALLINT      NOT NULL,
    age                         SMALLINT      NOT NULL,
    pay_1                       SMALLINT      NOT NULL,
    pay_2                       SMALLINT      NOT NULL,
    pay_3                       SMALLINT      NOT NULL,
    pay_4                       SMALLINT      NOT NULL,
    pay_5                       SMALLINT      NOT NULL,
    pay_6                       SMALLINT      NOT NULL,
    bill_amt1                   NUMERIC(14,2) NOT NULL,
    bill_amt2                   NUMERIC(14,2) NOT NULL,
    bill_amt3                   NUMERIC(14,2) NOT NULL,
    bill_amt4                   NUMERIC(14,2) NOT NULL,
    bill_amt5                   NUMERIC(14,2) NOT NULL,
    bill_amt6                   NUMERIC(14,2) NOT NULL,
    pay_amt1                    NUMERIC(14,2) NOT NULL,
    pay_amt2                    NUMERIC(14,2) NOT NULL,
    pay_amt3                    NUMERIC(14,2) NOT NULL,
    pay_amt4                    NUMERIC(14,2) NOT NULL,
    pay_amt5                    NUMERIC(14,2) NOT NULL,
    pay_amt6                    NUMERIC(14,2) NOT NULL,
    default_payment_next_month  SMALLINT      NOT NULL,
    ingested_at                 TIMESTAMPTZ   NOT NULL DEFAULT now(),
    PRIMARY KEY (customer_id, reference_date)
);

-- =============================================================================
-- CAMADA SILVER: saneamento de categorias inválidas, tipagem e qualidade
-- =============================================================================
CREATE TABLE IF NOT EXISTS silver.credit_applications (
    customer_id                 BIGINT        NOT NULL,
    reference_date              DATE          NOT NULL,
    batch_slot                  SMALLINT      NOT NULL,
    limit_bal                   NUMERIC(14,2) NOT NULL,
    sex                         SMALLINT      NOT NULL,
    sex_label                   TEXT          NOT NULL,
    education                   SMALLINT      NOT NULL,
    education_label             TEXT          NOT NULL,
    marriage                    SMALLINT      NOT NULL,
    marriage_label              TEXT          NOT NULL,
    age                         SMALLINT      NOT NULL,
    pay_1                       SMALLINT      NOT NULL,
    pay_2                       SMALLINT      NOT NULL,
    pay_3                       SMALLINT      NOT NULL,
    pay_4                       SMALLINT      NOT NULL,
    pay_5                       SMALLINT      NOT NULL,
    pay_6                       SMALLINT      NOT NULL,
    bill_amt1                   NUMERIC(14,2) NOT NULL,
    bill_amt2                   NUMERIC(14,2) NOT NULL,
    bill_amt3                   NUMERIC(14,2) NOT NULL,
    bill_amt4                   NUMERIC(14,2) NOT NULL,
    bill_amt5                   NUMERIC(14,2) NOT NULL,
    bill_amt6                   NUMERIC(14,2) NOT NULL,
    pay_amt1                    NUMERIC(14,2) NOT NULL,
    pay_amt2                    NUMERIC(14,2) NOT NULL,
    pay_amt3                    NUMERIC(14,2) NOT NULL,
    pay_amt4                    NUMERIC(14,2) NOT NULL,
    pay_amt5                    NUMERIC(14,2) NOT NULL,
    pay_amt6                    NUMERIC(14,2) NOT NULL,
    default_payment_next_month  SMALLINT      NOT NULL,
    data_quality_notes          TEXT          NOT NULL,
    cleaned_at                  TIMESTAMPTZ   NOT NULL DEFAULT now(),
    PRIMARY KEY (customer_id, reference_date)
);

-- =============================================================================
-- CAMADA GOLD: feature store histórica para treino e scoring
-- =============================================================================
CREATE TABLE IF NOT EXISTS gold.customer_features (
    customer_id                 BIGINT        NOT NULL,
    reference_date              DATE          NOT NULL,
    limit_bal                   NUMERIC(14,2) NOT NULL,
    age                         SMALLINT      NOT NULL,
    sex                         SMALLINT      NOT NULL,
    education                   SMALLINT      NOT NULL,
    marriage                    SMALLINT      NOT NULL,
    pay_1                       SMALLINT      NOT NULL,
    pay_2                       SMALLINT      NOT NULL,
    pay_3                       SMALLINT      NOT NULL,
    pay_4                       SMALLINT      NOT NULL,
    pay_5                       SMALLINT      NOT NULL,
    pay_6                       SMALLINT      NOT NULL,
    utilization_m1              NUMERIC(10,4) NOT NULL,
    avg_utilization_6m          NUMERIC(10,4) NOT NULL,
    max_delay_6m                SMALLINT      NOT NULL,
    latest_delay_m1             SMALLINT      NOT NULL,
    delinquent_months_6m        SMALLINT      NOT NULL,
    total_bill_6m               NUMERIC(14,2) NOT NULL,
    total_pay_6m                NUMERIC(14,2) NOT NULL,
    payment_ratio_6m            NUMERIC(10,4) NOT NULL,
    bill_trend_m1_m6            NUMERIC(10,4) NOT NULL,
    default_payment_next_month  SMALLINT      NOT NULL,
    created_at                  TIMESTAMPTZ   NOT NULL DEFAULT now(),
    PRIMARY KEY (customer_id, reference_date)
);

-- =============================================================================
-- CAMADA GOLD: ofertas de crédito personalizadas (idempotente por PK composta)
-- =============================================================================
CREATE TABLE IF NOT EXISTS gold.credit_offers (
    customer_id     BIGINT        NOT NULL,
    reference_date  DATE          NOT NULL,
    pd_score        NUMERIC(6,4)  NOT NULL,
    credit_score    INTEGER       NOT NULL,
    risk_band       TEXT          NOT NULL,
    offer_status    TEXT          NOT NULL,
    current_limit   NUMERIC(14,2) NOT NULL,
    approved_limit  NUMERIC(14,2) NOT NULL,
    interest_rate   NUMERIC(6,4),
    policy_reason   TEXT          NOT NULL,
    model_name      TEXT          NOT NULL,
    model_version   TEXT          NOT NULL,
    mlflow_run_id   TEXT          NOT NULL,
    updated_at      TIMESTAMPTZ   NOT NULL DEFAULT now(),
    PRIMARY KEY (customer_id, reference_date)
);

-- =============================================================================
-- CAMADA GOLD: resumo executivo por lote de execução
-- =============================================================================
CREATE TABLE IF NOT EXISTS gold.offer_batch_summary (
    reference_date       DATE           PRIMARY KEY,
    batch_slot           SMALLINT       NOT NULL,
    total_customers      INTEGER        NOT NULL,
    approved_count       INTEGER        NOT NULL,
    restricted_count     INTEGER        NOT NULL,
    rejected_count       INTEGER        NOT NULL,
    approval_rate        NUMERIC(6,4)   NOT NULL,
    avg_credit_score     NUMERIC(7,2)   NOT NULL,
    total_current_limit  NUMERIC(16,2)  NOT NULL,
    total_approved_limit NUMERIC(16,2)  NOT NULL,
    model_name           TEXT           NOT NULL,
    model_version        TEXT           NOT NULL,
    updated_at           TIMESTAMPTZ    NOT NULL DEFAULT now()
);

-- =============================================================================
-- AUDITORIA E RESILIÊNCIA: histórico de execuções, retries e falhas
-- =============================================================================
CREATE TABLE IF NOT EXISTS gold.pipeline_audit_log (
    id              BIGSERIAL     PRIMARY KEY,
    dag_id          TEXT          NOT NULL,
    run_id          TEXT          NOT NULL,
    reference_date  DATE,
    task_id         TEXT          NOT NULL,
    status          TEXT          NOT NULL,
    try_number      INTEGER       NOT NULL DEFAULT 1,
    rows_affected   INTEGER,
    details         TEXT,
    logged_at       TIMESTAMPTZ   NOT NULL DEFAULT now()
);

-- Views para consulta rápida durante demonstração e análise
CREATE OR REPLACE VIEW gold.v_offer_distribution AS
SELECT
    reference_date,
    risk_band,
    offer_status,
    COUNT(*)                        AS customers,
    ROUND(AVG(credit_score), 1)     AS avg_credit_score,
    ROUND(AVG(pd_score), 4)         AS avg_pd_score,
    ROUND(AVG(approved_limit), 2)   AS avg_approved_limit,
    SUM(approved_limit)             AS total_approved_limit
FROM gold.credit_offers
GROUP BY reference_date, risk_band, offer_status
ORDER BY reference_date DESC, risk_band, offer_status;
