# Pipeline de Oferta de Crédito (Airflow + MLflow)

Projeto final de Orquestração de Workflow. Pipeline que ingere dados de clientes de um banco,
calcula um score de crédito com modelos rastreados no MLflow e gera ofertas de crédito
(limite e taxa) por cliente.

> **Status:** esqueleto inicial. Infraestrutura sobe; as tarefas da DAG ainda são stubs.

## Arquitetura (planejada)

```
Dataset público UCI (CSV em data/raw, lotes diários simulados)
   │
   ▼
 Bronze ──► Silver ──► Features (gold) ──► Treino (MLflow) ──► Score + Oferta (gold.credit_offers)
        Airflow orquestra todas as etapas (@daily, retries, callbacks)
```

| Componente | Função |
|---|---|
| Apache Airflow | Orquestração, agendamento, retries, observabilidade |
| MLflow | Tracking de experimentos e Model Registry |
| PostgreSQL | Metadados do Airflow/MLflow e dados (schemas `bronze`, `silver`, `gold`) |

## Dataset

**Default of Credit Card Clients** (UCI Machine Learning Repository, licença CC BY 4.0).
30.000 clientes de um banco de Taiwan (2005), com limite de crédito, dados demográficos,
histórico de atrasos (`pay_1..6`), faturas (`bill_amt1..6`), pagamentos (`pay_amt1..6`) e o alvo
`default_payment_next_month` (~22% de inadimplentes).

- Fonte: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- Arquivo versionado no repositório: `data/raw/default_credit_card_clients.csv`
  (convertido do `.xls` original; colunas em snake_case, `ID` → `customer_id`, `PAY_0` → `pay_1`).
  Assim o pipeline roda sem depender de internet.
- Como é um arquivo estático, a chegada de dados novos será **simulada em lotes diários**
  (cada execução da DAG ingere uma fatia de clientes), o que permite demonstrar incrementalidade e idempotência.

## Como executar

```bash
cp .env.example .env
docker compose up --build
```

- Airflow: http://localhost:8080 (admin / admin)
- MLflow: http://localhost:5000

## Estrutura

```
dags/      DAGs do Airflow
src/       Lógica das tarefas (a implementar)
docker/    Init SQL do Postgres
data/      Dados locais (ignorado pelo git)
```

## Requisitos do trabalho: situação

| Requisito | Plano | Status |
|---|---|---|
| Agendamento | `@daily` | esqueleto |
| Resiliência | retries com backoff + `on_failure_callback` | esqueleto |
| Idempotência | UPSERT por `(customer_id, reference_date)` | tabela criada |
| Modularidade | tasks separadas + código em `src/` | esqueleto |
| Persistência | Postgres + MLflow Registry | infra pronta |
| Observabilidade | UI Airflow + MLflow | infra pronta |
| Docker | `docker compose up` | pronto (não testado) |

## Próximos passos

1. Ingerir o CSV em lotes diários para `bronze.*`
2. Implementar silver e features
3. Treinar múltiplos modelos e registrar o melhor no MLflow
4. Gerar ofertas com UPSERT
5. Documentar decisões técnicas e gravar o pitch em vídeo
