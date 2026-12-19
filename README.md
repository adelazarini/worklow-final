# Motor de Score e Oferta de Crédito Bancário (Airflow + MLflow)

Projeto final da disciplina de **Orquestração de Workflow** (Pós-graduação — PUC Minas). O projeto implementa um pipeline completo de dados e Machine Learning em ambiente bancário para **avaliação de risco de inadimplência e geração automatizada de ofertas de crédito** (score de crédito, faixa de risco, limite sugerido e taxa de juros mensal).

> **Autor:** André Luís da Silva Lazarini · **Professor:** Reinaldo Carlos Mendes · **Repositório:** <https://github.com/adelazarini/worklow-final>
>
> **Pitch em Vídeo (5–10 min):** <https://youtu.be/HfwsBKW908I>
>
> **Relatório técnico completo:** [`docs/RELATORIO.md`](docs/RELATORIO.md) · **Artigo (PDF):** [`docs/ARTIGO.pdf`](docs/ARTIGO.pdf) · **Apresentação (slides PDF):** [`docs/APRESENTACAO.pdf`](docs/APRESENTACAO.pdf)

---

## 1. Problema e Contexto de Negócio

Instituições financeiras precisam decidir diariamente **a quem oferecer crédito, qual limite aprovar e qual taxa cobrar**, equilibrando expansão de carteira e controle de inadimplência. Processos manuais ou scripts isolados sem orquestração sofrem com reprocessamentos duplicados, falhas silenciosas na ingestão e falta de rastreabilidade sobre qual versão do modelo tomou cada decisão de crédito.

Este pipeline resolve esse cenário ponta a ponta:
1. Ingere diariamente lotes de clientes em uma arquitetura **Medalhão** (`bronze` → `silver` → `gold`) no PostgreSQL.
2. Padroniza anomalias reais dos dados e constrói atributos financeiros comportamentais (utilização do limite, histórico de atrasos, razão pagamento/fatura e tendência de dívida).
3. Treina e compara **3 famílias de modelos** no **MLflow**, registra curvas/matrizes diagnósticas e promove automaticamente a versão campeã (`@champion`) no **Model Registry**.
4. Aplica a **política bancária de crédito** (combinação da probabilidade de inadimplência prevista pelo modelo com regras de alçada) e persiste as ofertas finais de forma **idempotente**.

---

## 2. Arquitetura da Solução

```mermaid
flowchart LR
    CSV["Dataset Público UCI<br/>default_credit_card_clients.csv<br/>(30.000 clientes, 10 lotes)"]

    subgraph AF["Apache Airflow (LocalExecutor | @daily)"]
        direction LR
        subgraph G1["TaskGroup: medallion_etl"]
            T1["1. ingest_bronze<br/>(retries + backoff)"]
            T2["2. transform_silver<br/>(limpeza + dedup)"]
            T3["3. build_features<br/>(atributos bancários)"]
        end
        subgraph G2["TaskGroup: mlops_credito"]
            T4["4. train_models<br/>(3 modelos + MLflow)"]
            T5["5. score_and_offer<br/>(motor de oferta)"]
            T6["6. validate_outputs<br/>(data quality gate)"]
        end
        T1 --> T2 --> T3 --> T4 --> T5 --> T6
    end

    subgraph PG["PostgreSQL 16 (credit DB)"]
        B[("bronze.credit_applications")]
        S[("silver.credit_applications")]
        GF[("gold.customer_features")]
        GO[("gold.credit_offers<br/>gold.offer_batch_summary<br/>gold.pipeline_audit_log")]
    end

    subgraph ML["MLflow Server (:5000)"]
        EXP["Tracking Server<br/>(Métricas, Params, Plots)"]
        REG["Model Registry<br/>credit_default_model@champion"]
    end

    CSV --> T1
    T1 -->|UPSERT| B
    B --> T2 -->|UPSERT| S
    S --> T3 -->|UPSERT| GF
    GF --> T4 -->|Log + Registro| EXP --> REG
    REG -->|Load @champion| T5
    T5 -->|UPSERT| GO
    T6 -->|Verifica contagens| PG
```

### Fluxo das Camadas e Serviços

| Componente / Camada | Tecnologia | Responsabilidade |
|---|---|---|
| **Orquestrador** | Apache Airflow `2.10.5` (`LocalExecutor`) | Agendamento `@daily`, dois `TaskGroup`s (`medallion_etl` e `mlops_credito`), retries com backoff, Connection `credit_db`, callbacks e UI (`:8080`) |
| **Tracking & Registry** | MLflow `2.17.2` (`--serve-artifacts`) | Rastreamento de experimentos, artefatos visuais (ROC, matriz de confusão, distribuição de PD) e versionamento `@champion` (`:5001` no host → `:5000` no container) |
| **Banco de Dados** | PostgreSQL `16` | Três bancos isolados: `airflow` (metadados do orquestrador), `mlflow` (experimentos/registry) e `credit` (Medalhão + auditoria) |
| **Camada Bronze** | `bronze.credit_applications` | Carga fiel do lote diário por `(customer_id, reference_date)` com rastreabilidade (`batch_slot`, `ingested_at`) |
| **Camada Silver** | `silver.credit_applications` | Deduplicação, tipagem estrita, filtro de registros inválidos e normalização de códigos anômalos (`education`, `marriage`) com `data_quality_notes` |
| **Camada Gold (Features)** | `gold.customer_features` | Engenharia de 9 métricas financeiras + histórico demográfico e de atraso para treino cumulativo e scoring |
| **Camada Gold (Ofertas)** | `gold.credit_offers` & `gold.offer_batch_summary` | Decisão final de crédito por cliente e KPIs consolidados do lote |
| **Auditoria** | `gold.pipeline_audit_log` | Registro estruturado de sucessos, retries e falhas disparado pelas tasks e callbacks do Airflow |

---

## 3. Dataset Utilizado

- **Nome:** *Default of Credit Card Clients* (UCI Machine Learning Repository, licença CC BY 4.0)
- **Fonte:** https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- **Arquivo versionado:** `data/raw/default_credit_card_clients.csv` (30.000 clientes, 25 colunas, sem valores nulos, ~22,1% de inadimplentes em `default_payment_next_month`).
- **Estratégia de lotes diários:** como o CSV público é estático, os 30.000 clientes são particionados deterministicamente em 10 coortes balanceadas de 3.000 clientes (`(customer_id - 1) % 10`). A cada execução, a data `ds` seleciona o lote via `date.toordinal() % 10` (ou parâmetro manual `batch_slot`), permitindo simular chegadas diárias sem depender de internet ou APIs externas sujeitas a login.

---

## 4. Engenharia de Features e Política de Crédito

### Atributos construídos na camada Gold (`src/features.py`)
Além dos atributos demográficos, limite vigente (`limit_bal`) e histórico de status (`pay_1..pay_6`), a camada Gold deriva:
- `utilization_m1` e `avg_utilization_6m`: razão entre fatura positiva e limite vigente (mês atual e média em 6 meses).
- `latest_delay_m1`, `max_delay_6m`, `delinquent_months_6m`: atraso recente, pior atraso e quantidade de meses em atraso nos últimos 6 meses.
- `total_bill_6m`, `total_pay_6m`, `payment_ratio_6m`: capacidade de amortização (total pago / total faturado em 6 meses).
- `bill_trend_m1_m6`: variação da dívida entre o mês 6 e o mês atual normalizada pelo limite.

### Regras de Oferta de Crédito (`src/credit_policy.py`)
O modelo estima a **Probabilidade de Default (`pd_score`)**, convertida em um **Credit Score (0 a 1000)** via `(1 - pd_score) * 1000`, combinado com regra de alçada bancária:

| Condição | Faixa | Status da Oferta | Regra de Limite | Taxa Mensal |
|---|---|---|---|---|
| `latest_delay_m1 >= 2` (regra dura de alçada) | `D` | `REJECTED` | `0.00` | — |
| `pd_score < 0.12` | `A` | `APPROVED` | `+30%` sobre o limite atual | `1,99% a.m.` |
| `0.12 <= pd_score < 0.22` | `B` | `APPROVED` | `+10%` sobre o limite atual | `2,99% a.m.` |
| `0.22 <= pd_score < 0.35` | `C` | `APPROVED_WITH_RESTRICTION` | `80%` do limite atual (cautelar) | `4,49% a.m.` |
| `pd_score >= 0.35` | `D` | `REJECTED` | `0.00` | — |

*(Limites aprovados são arredondados para múltiplos de 100, com piso de 5.000 e teto de 1.500.000.)*

---

## 5. Ferramentas e Decisões Técnicas Relevantes

| Decisão | Alternativa descartada | Justificativa técnica |
|---|---|---|
| **Apache Airflow (`LocalExecutor` + `TaskGroup`)** | Prefect / `CeleryExecutor` / `SequentialExecutor` | O problema é **batch diário (`@daily`)** orientado à data lógica (`ds`) com *backfills* controlados — ponto forte do Airflow (enquanto Prefect brilha mais em fluxos *event-driven*). `LocalExecutor` entrega paralelismo no Postgres sem exigir Redis/Celery; os `TaskGroup`s com `prefix_group_id=False` organizam o grafo sem alterar `task_id`s de auditoria. |
| **Connection `credit_db` resolvida na DAG** | Senha fixa em código / acoplamento de `src/` ao Hook | O `airflow-init` cadastra a Airflow Connection `credit_db` (criptografada com `AIRFLOW__CORE__FERNET_KEY`), e a DAG resolve a URI via `BaseHook`. Os módulos em `src/` seguem em Python puro aceitando `db_uri`, mantendo total testabilidade fora do Airflow. |
| **Idempotência por `UPSERT` + PK composta `(customer_id, reference_date)`** | `APPEND` simples ou `TRUNCATE` total | `APPEND` duplicaria ofertas ao reprocessar um dia; `TRUNCATE` apagaria o histórico de datas anteriores. O `INSERT ... ON CONFLICT DO UPDATE` em `src/db.py` permite re-executar qualquer `ds` sem duplicidade e preserva a série histórica. |
| **Resiliência com backoff + `simulate_transient_failure`** | Apenas falha seca sem retry | Tasks configuradas com `retries=3`, `retry_delay=15s`, `retry_exponential_backoff=True`, `on_retry_callback` e `on_failure_callback` gravando auditoria em `gold.pipeline_audit_log`. O parâmetro `simulate_transient_failure` permite testar o retry em produção controlada ou demonstração. |
| **Sem `class_weight="balanced"` nos classificadores** | Balanceamento sintético de pesos | Pesos artificiais distorcem `predict_proba` para perto de `0.50`, quebrando os limiares da política de crédito (`0.12`, `0.22`, `0.35`). Manter o prior natural preserva a calibração da PD (medida via `brier_score`), mantendo alta discriminação (`roc_auc` e `ks_statistic`). |
| **Promoção condicional via alias `@champion` no MLflow** | Sobrescrever sempre ou usar estágio legado | O MLflow `2.x` padronizou **Model Aliases** (`@champion`). O pipeline compara `LogisticRegression`, `RandomForest` e `HistGradientBoosting`, registra o melhor da execução e só promove `@champion` se empatar/superar a AUC anterior ou treinar sobre base histórica ampliada. Um *backfill* (data anterior ao campeão) nunca o derruba. |
| **Treino idempotente no MLflow** | Criar novas runs a cada reexecução | O MLflow é *append-only*: sem proteção, reprocessar um dia criaria versões idênticas no Registry. Cada versão guarda `training_reference_date`, `training_rows` e `training_data_hash`; se já existe uma versão para a mesma data, tamanho e hash dos dados, o treino é reaproveitado. |
| **CSV versionado + `mlflow-skinny` no Airflow** | Download em runtime / `mlflow` completo no worker | Commitar o CSV CC BY 4.0 garante reprodutibilidade offline ao avaliador; usar `mlflow-skinny` no container do Airflow evita conflitos de dependências (`Flask`, `SQLAlchemy`, `numpy`) com o Airflow `2.10.5`. |

---

## 6. Como Executar do Zero

### Pré-requisitos
- Docker e Docker Compose instalados e em execução.

### Passo 1 — Subir toda a stack

```bash
cp .env.example .env   # opcional: há valores padrão no docker-compose.yml
docker compose up --build
```

Aguarde os healthchecks de `postgres`, `mlflow`, `airflow-init`, `airflow-webserver` e `airflow-scheduler`.

### Acessos
- **Apache Airflow UI:** http://localhost:8080 (usuário `admin` / senha `admin`)
- **MLflow UI:** http://localhost:5001 (experimento `credit-default-scoring` e modelo `credit_default_model` — mapeado na `5001` para evitar conflito com o AirPlay Receiver na `5000` do macOS)
- **PostgreSQL:** `localhost:5433` (usuário `credit` / senha `credit` / banco `credit` — mapeado na `5433` para evitar conflito com Postgres local na `5432`)

A DAG **`credit_offer_pipeline`** já inicia desbloqueada (`DAGS_ARE_PAUSED_AT_CREATION=false`) e dispara automaticamente sua primeira execução agendada.

---

## 7. Como Demonstrar os Requisitos no Relatório e no Vídeo

### A. Testar Idempotência (re-execução sem duplicidade)
1. Verifique a contagem após a primeira execução:
   ```bash
   docker compose exec postgres psql -U credit -d credit -c \
     "SELECT reference_date, COUNT(*) AS rows, COUNT(DISTINCT customer_id) AS unique_customers FROM gold.credit_offers GROUP BY reference_date ORDER BY reference_date;"
   ```
2. Na UI do Airflow, limpe (**Clear**) a execução ou dispare novamente para a mesma `logical_date` (`ds`).
3. Execute o mesmo SQL novamente: a quantidade de linhas para aquela `reference_date` permanece exatamente igual (**3.000**), com `updated_at` atualizado.
4. No MLflow, o número de runs e de versões do modelo **não aumenta**: o treino é reaproveitado quando a mesma data é reprocessada com a mesma base (`training_reference_date` + `training_rows` + `training_data_hash`). Um *backfill* de data anterior também **não derruba** o `@champion`.

### B. Testar Incrementalidade (novo lote diário)
Na UI do Airflow, clique em **Trigger DAG w/ config** alterando a **Logical Date** para o dia seguinte (ou informando `{"batch_slot": 3}`):
- Novo lote de 3.000 clientes é ingerido na Bronze/Silver.
- A tabela `gold.customer_features` passa a acumular 6.000 clientes históricos para o treino.
- O MLflow registra uma nova rodada de comparação de modelos sobre a base ampliada.

### C. Testar Resiliência (retry automático + auditoria)
Na UI do Airflow, clique em **Trigger DAG w/ config** e marque **`simulate_transient_failure = true`**:
- A task `ingest_bronze` falha propositalmente na tentativa 1 (`ConnectionError`), dispara `on_retry_callback`, aguarda ~15s e se recupera automaticamente na tentativa 2 (`up_for_retry` → `success`).
- Consulte a trilha de auditoria no Postgres:
  ```bash
  docker compose exec postgres psql -U credit -d credit -c \
    "SELECT task_id, status, try_number, rows_affected, logged_at FROM gold.pipeline_audit_log ORDER BY id DESC LIMIT 15;"
  ```

### D. Consultar Resultados de Negócio (Ofertas de Crédito)
```bash
docker compose exec postgres psql -U credit -d credit -c \
  "SELECT * FROM gold.offer_batch_summary ORDER BY reference_date DESC;"

docker compose exec postgres psql -U credit -d credit -c \
  "SELECT * FROM gold.v_offer_distribution;"
```

> **Resultados da execução de referência (`2026-12-15` e `2026-12-16`, mesmos números do [Relatório](docs/RELATORIO.md) e dos [Slides](docs/APRESENTACAO.pdf)):**
> - **Modelos (MLflow):** com `3.000` clientes (`15/12`), venceu `logistic_regression` (`v1`, AUC `0,729`, KS `0,386`); com `6.000` clientes (`16/12`), venceu `random_forest` (`v2 @champion`, AUC `0,769`, KS `0,441`, Brier `0,135`).
> - **Política (`16/12`):** `78,8%` de aprovação (`2.100` aprovados + `263` com restrição), score médio `777,0` e inadimplência real observada nos `6.000` clientes crescendo de `4,5%` (Faixa A) até `58,9%` (Faixa D).

### E. Executar Testes Unitários
```bash
docker compose exec airflow-scheduler python -m unittest discover -s tests -v
```

---

## 8. Estrutura do Repositório

```text
├── dags/
│   └── credit_offer_pipeline.py   # DAG Airflow (TaskGroups, Connection credit_db, retries, callbacks)
├── src/
│   ├── config.py                  # Parâmetros centralizados e listas de features
│   ├── db.py                      # Engine SQLAlchemy, UPSERT idempotente e auditoria
│   ├── ingest.py                  # Bronze: partição determinística e carga idempotente
│   ├── silver.py                  # Silver: saneamento UCI, tipagem e deduplicação
│   ├── features.py                # Gold: engenharia de atributos financeiros bancários
│   ├── credit_policy.py           # Regras de faixa de risco, limite e taxa de juros
│   ├── train.py                   # Treino comparativo (3 modelos), plots e MLflow Registry
│   └── scoring.py                 # Scoring com @champion e resumo executivo do lote
├── tests/
│   ├── test_credit_policy.py      # Testes da política bancária de concessão
│   ├── test_dag_integrity.py      # Testes de topologia da DAG, TaskGroups e Connection credit_db
│   ├── test_pipeline_transforms.py# Testes de Silver, Features e particionamento
│   └── test_train_idempotency.py  # Testes de hash dos dados e idempotência no MLflow
├── docs/
│   ├── APRESENTACAO.pdf           # Apresentação executiva (10 slides 16:9 em PDF)
│   ├── ARTIGO.pdf                 # Artigo técnico-científico consolidado em PDF
│   └── RELATORIO.md               # Relatório técnico com métricas e evidências
├── docker/
│   └── postgres/init.sql          # Criação dos 3 bancos, schemas Medalhão, tabelas e view
├── data/
│   └── raw/default_credit_card_clients.csv
├── docker-compose.yml
├── Dockerfile.airflow
├── Dockerfile.mlflow
├── requirements.txt
└── .env.example
```

---

## 9. Requisitos do Trabalho: Checklist Final

| Requisito | Implementação no Projeto |
|---|---|
| **Agendamento ou trigger** | DAG `@daily` com suporte a execução manual parametrizada (`params`) |
| **Resiliência** | `retries=3`, backoff exponencial, `on_retry_callback`, `on_failure_callback` e `simulate_transient_failure` |
| **Idempotência** | `UPSERT` (`ON CONFLICT DO UPDATE`) por `(customer_id, reference_date)` em todas as camadas + treino reaproveitado no MLflow para a mesma data/base |
| **Modularidade** | Orquestração desacoplada em `dags/` (com `TaskGroup`s e Connection `credit_db`) e domínio testável em `src/` (`16` testes com `unittest`) |
| **Persistência** | PostgreSQL (`bronze`, `silver`, `gold`) + MLflow Tracking/Model Registry |
| **Observabilidade** | Airflow UI (`:8080`), MLflow UI (`:5001`), métricas/gráficos e `gold.pipeline_audit_log` |
| **Docker** | Stack completa reproduzível com `docker compose up --build` |
