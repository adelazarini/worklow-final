# Relatório Técnico — Motor de Score e Oferta de Crédito Bancário

**Curso / Disciplina:** Pós-graduação PUC Minas · Orquestração de Workflow — Projeto Final
**Stack:** Apache Airflow 2.10.5 · MLflow 2.17.2 · PostgreSQL 16 · scikit-learn 1.5.2 · Docker Compose
**Autor:** André Luís da Silva Lazarini · **Professor:** Reinaldo Carlos Mendes
**Repositório:** <https://github.com/adelazarini/worklow-final> · **Vídeo:** <https://youtu.be/HfwsBKW908I> · **Artigo:** [`docs/ARTIGO.pdf`](ARTIGO.pdf)

> Todos os números deste relatório foram obtidos executando o pipeline a partir do zero (`docker compose down -v` → `up`) e consultando o Postgres e o MLflow. Os comandos para reproduzi-los estão no [Apêndice A](#apêndice-a--consultas-para-reproduzir-as-evidências).

---

## 1. Resumo executivo

O projeto implementa, de ponta a ponta, o processo que um banco executa para **decidir a quem oferecer crédito, com qual limite e a qual taxa**. A cada execução diária, o Airflow orquestra seis tarefas: ingere um lote de clientes, limpa e padroniza os dados, calcula atributos de risco, treina e compara três modelos no MLflow, aplica a política de crédito e valida a consistência do resultado.

| Indicador | Resultado |
|---|---|
| Base | 30.000 clientes (UCI), em 10 lotes de 3.000 |
| Tempo de uma execução completa | ≈ 17 s (lote de 3.000 clientes) |
| Melhor modelo (execução com 6.000 clientes) | Random Forest — AUC 0,769 · KS 0,441 · Brier 0,135 (validação hold-out de 20 %); com 3.000 clientes venceu Regressão Logística (AUC 0,729) |
| Separação entre faixas de risco | Inadimplência real de **4,5 % (faixa A)** a **58,9 % (faixa D)** |
| Idempotência | Reexecutar um dia (2026-12-15) mantém 3.000 linhas/3.000 clientes únicos e **não cria nova versão de modelo** |
| Resiliência | Falha simulada → retry automático (delay de 15 s) → sucesso na 2ª tentativa, tudo auditado |
| Testes unitários | 16/16 passando |

---

## 2. Problema e contexto

Decidir crédito exige combinar três coisas que, quando feitas à mão ou em scripts soltos, falham de forma silenciosa:

1. **Dados novos chegam todo dia** e podem falhar na origem (core bancário, bureau de crédito).
2. **O modelo de risco precisa ser reavaliado** conforme a base cresce, com rastreabilidade de qual versão tomou cada decisão.
3. **Reprocessar não pode gerar duplicidade** nem alterar decisões passadas sem registro.

O pipeline resolve os três pontos: orquestração com retry e auditoria (Airflow), versionamento de modelos com `@champion` (MLflow) e gravações idempotentes (`UPSERT`) em todas as camadas.

---

## 3. Dados

**Fonte:** *Default of Credit Card Clients* — UCI Machine Learning Repository, licença CC BY 4.0
(<https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients>).

- 30.000 clientes, 25 colunas, sem valores nulos, **22,12 % de inadimplentes** (`default_payment_next_month`).
- O arquivo está versionado em `data/raw/`, então o projeto roda **sem internet e sem login** em qualquer máquina.
- Por ser um arquivo estático, a chegada diária de dados é **simulada**: os clientes são divididos deterministicamente em 10 lotes de 3.000 por `(customer_id − 1) mod 10`, e a data de execução escolhe o lote por `data.toordinal() mod 10`. Os testes confirmam que os 10 lotes cobrem os 30.000 clientes sem sobreposição.

### 3.1 Qualidade dos dados (camada Silver)

Em 6.000 clientes processados (2 lotes), a camada Silver encontrou e tratou:

| Anomalia | Ocorrências | Tratamento |
|---|---|---|
| `education` fora do domínio documentado (0, 5, 6) | 69 | Normalizado para `4` (outros) e anotado em `data_quality_notes` |
| `marriage = 0` (não documentado) | 16 | Normalizado para `3` (outros) |
| Fatura negativa (saldo credor) | 129 no mês 1 (388 em qualquer dos 6 meses) | Mantida; tratada como uso de limite = 0 nas features |
| Duplicidade, idade < 18 ou limite ≤ 0 | 0 nesta base | Regras existem e são cobertas por teste unitário |

---

## 4. Arquitetura

```mermaid
flowchart LR
    CSV["CSV UCI<br/>30.000 clientes<br/>10 lotes de 3.000"]

    subgraph AF["Apache Airflow — LocalExecutor — @daily"]
        direction LR
        subgraph G1["TaskGroup: medallion_etl"]
            T1["ingest_bronze"] --> T2["transform_silver"] --> T3["build_features"]
        end
        subgraph G2["TaskGroup: mlops_credito"]
            T4["train_models"] --> T5["score_and_offer"] --> T6["validate_outputs"]
        end
        T3 --> T4
    end

    subgraph PG["PostgreSQL 16 — banco credit"]
        B[("bronze.credit_applications")]
        S[("silver.credit_applications")]
        F[("gold.customer_features")]
        O[("gold.credit_offers<br/>gold.offer_batch_summary")]
        A[("gold.pipeline_audit_log")]
    end

    subgraph ML["MLflow :5001"]
        EXP["Tracking<br/>métricas, parâmetros, gráficos"]
        REG["Model Registry<br/>credit_default_model @champion"]
    end

    CSV --> T1 -->|UPSERT| B
    B --> T2 -->|UPSERT| S
    S --> T3 -->|UPSERT| F
    F --> T4 --> EXP --> REG
    REG -->|carrega @champion| T5 -->|UPSERT| O
    T1 & T2 & T3 & T4 & T5 & T6 -.->|eventos SUCCESS / RETRY / FAILED| A
```

### 4.1 Serviços (Docker Compose)

| Serviço | Imagem | Porta no host | Função |
|---|---|---|---|
| `postgres` | `postgres:16` | 5433 | Três bancos: `airflow`, `mlflow`, `credit` |
| `mlflow` | `python:3.11-slim` + MLflow 2.17.2 | 5001 | Tracking server e Model Registry (`--serve-artifacts`) |
| `airflow-init` | Airflow 2.10.5 | — | Migra o banco, cria o usuário admin e cadastra a Connection `credit_db` |
| `airflow-webserver` | Airflow 2.10.5 | 8080 | Interface de observabilidade |
| `airflow-scheduler` | Airflow 2.10.5 | — | Agendamento e execução (`LocalExecutor`) |

### 4.2 Camadas de dados (Medalhão)

| Camada | Tabela | Chave primária | Conteúdo |
|---|---|---|---|
| Bronze | `bronze.credit_applications` | `(customer_id, reference_date)` | Cópia fiel do lote + `batch_slot` e `ingested_at` |
| Silver | `silver.credit_applications` | `(customer_id, reference_date)` | Deduplicada, tipada, categorias normalizadas, rótulos e `data_quality_notes` |
| Gold | `gold.customer_features` | `(customer_id, reference_date)` | 17 atributos numéricos + 3 categóricos + alvo |
| Gold | `gold.credit_offers` | `(customer_id, reference_date)` | PD, score, faixa, status, limite aprovado, taxa, versão do modelo e `mlflow_run_id` |
| Gold | `gold.offer_batch_summary` | `reference_date` | KPIs por lote |
| Gold | `gold.pipeline_audit_log` | `id` | Trilha de execução (sucesso, retry, falha) |

A chave composta é a base da idempotência: todo `INSERT` usa `ON CONFLICT (...) DO UPDATE`.

---

## 5. Orquestração (Airflow)

A DAG `credit_offer_pipeline` roda `@daily`, com `max_active_runs=1` e `catchup=False`, organizada em dois `TaskGroup`s (`medallion_etl` e `mlops_credito`, ambos com `prefix_group_id=False` para manter `task_id`s limpos na auditoria e no histórico). A conexão com o banco `credit` é gerenciada pela Airflow Connection `credit_db` (via `BaseHook` na DAG), preservando os módulos `src/` independentes do runtime do Airflow.

| # | Tarefa | O que faz | Saída (execução de 3.000 clientes) |
|---|---|---|---|
| 1 | `ingest_bronze` | Seleciona o lote do dia e faz UPSERT na Bronze | 3.000 linhas |
| 2 | `transform_silver` | Limpa, normaliza e deduplica | 3.000 linhas |
| 3 | `build_features` | Calcula os atributos de risco | 3.000 linhas |
| 4 | `train_models` | Treina 3 modelos e atualiza o Registry | 3.000 ou 6.000 clientes (acumulado) |
| 5 | `score_and_offer` | Pontua com o `@champion` e aplica a política | 3.000 ofertas |
| 6 | `validate_outputs` | Garante que as contagens batem entre camadas e não há duplicidade | Falha a DAG se houver inconsistência |

**Resiliência e auditoria.** `retries=3`, `retry_delay=15 s` com backoff exponencial (teto de 2 min), `on_retry_callback` e `on_failure_callback` gravando em `gold.pipeline_audit_log`. O status `SUCCESS` é gravado explicitamente por `_safe_audit` dentro de cada tarefa (em vez de um `on_success_callback` genérico) para registrar exatamente `rows_affected` e metadados sem duplicar linhas de log. A tarefa `ingest_bronze` aceita `simulate_transient_failure`, forçando `ConnectionError` na tentativa 1 para demonstrar o retry sem depender de uma falha real.

**Parâmetros em tempo de execução** (botão *Trigger DAG w/ config*): `simulate_transient_failure` (booleano) e `batch_slot` (0–9, opcional).

---

## 6. Modelagem e MLflow

### 6.1 Atributos (camada Gold)

Além de `limit_bal`, idade, sexo, escolaridade, estado civil e o histórico de status de pagamento (`pay_1..pay_6`), o pipeline deriva:

| Atributo | Interpretação de negócio |
|---|---|
| `utilization_m1`, `avg_utilization_6m` | Quanto do limite o cliente usa (mês atual e média de 6 meses) |
| `latest_delay_m1`, `max_delay_6m`, `delinquent_months_6m` | Atraso recente, pior atraso e quantos meses em atraso |
| `total_bill_6m`, `total_pay_6m`, `payment_ratio_6m` | Capacidade de amortização |
| `bill_trend_m1_m6` | A dívida está crescendo ou caindo |

### 6.2 Comparação de modelos

A cada execução, o pipeline treina as três famílias sobre **todos os clientes acumulados até a data** (split 80/20 estratificado, `random_state=42`) e registra cada uma como uma *run* no MLflow, com parâmetros, métricas e três gráficos (curva ROC, matriz de confusão e distribuição de PD).

| Execução | Modelo | Clientes | AUC | PR-AUC | KS | Brier |
|---|---|---|---|---|---|---|
| 2026-12-15 | **Regressão Logística (v1 ★)** | 3.000 | **0,729** | 0,445 | 0,386 | 0,152 |
| 2026-12-15 | Gradient Boosting | 3.000 | 0,722 | **0,468** | 0,364 | 0,150 |
| 2026-12-15 | Random Forest | 3.000 | 0,714 | 0,454 | **0,420** | **0,149** |
| 2026-12-16 | **Random Forest (v2 ★)** | 6.000 | **0,769** | **0,551** | 0,441 | **0,135** |
| 2026-12-16 | Regressão Logística | 6.000 | 0,766 | 0,523 | **0,444** | 0,137 |
| 2026-12-16 | Gradient Boosting | 6.000 | 0,762 | 0,541 | 0,430 | 0,138 |

Todas as métricas foram medidas no conjunto de validação (20 %), que o modelo não viu no treino. Na primeira execução com 3.000 clientes, a Regressão Logística lidera em AUC (0,729); quando a base dobra para 6.000 clientes, o Random Forest sobe para AUC 0,769 e KS 0,441 e assume o posto de `@champion`. Esse patamar (~0,77) é o esperado para este dataset público.

> **Leitura honesta dos números.** Com o limiar padrão de 0,5, o *recall* fica entre 0,31 e 0,40: o modelo deixa passar muitos inadimplentes se for usado como classificador binário. Por isso o pipeline **não usa 0,5**. Ele usa a probabilidade (PD) diretamente, em faixas de risco, o que torna a **calibração** (Brier) tão importante quanto a discriminação (AUC/KS).

### 6.3 Governança do modelo (`@champion`)

O Registry guarda cada modelo registrado como uma versão, e o alias `@champion` aponta para a versão em produção. As regras de promoção são:

- Sem campeão ainda: o melhor da execução é promovido.
- **Backfill** (data anterior à do campeão atual): **nunca** derruba o campeão, pois foi treinado com menos dados.
- Execução nova: promove se o AUC não piorar ou se a base de treino cresceu.
- Cada versão guarda as tags `training_reference_date`, `training_rows` e `training_data_hash`, que identificam exatamente de qual base ela veio.

---

## 7. Política de crédito e resultado de negócio

A probabilidade de inadimplência (`pd_score`) vira um **score de 0 a 1000** (`(1 − PD) × 1000`) e é combinada com uma regra de alçada:

| Condição | Faixa | Decisão | Limite | Taxa mensal |
|---|---|---|---|---|
| `pay_1 ≥ 2` (atraso recente) | D | Recusado | 0 | — |
| PD < 0,12 | A | Aprovado | +30 % | 1,99 % |
| 0,12 ≤ PD < 0,22 | B | Aprovado | +10 % | 2,99 % |
| 0,22 ≤ PD < 0,35 | C | Aprovado com restrição | 80 % do atual | 4,49 % |
| PD ≥ 0,35 | D | Recusado | 0 | — |

Limites são arredondados a múltiplos de 100, com piso de 5.000 e teto de 1.500.000.

### 7.1 Resultado do lote de 2026-12-16 (3.000 clientes)

| Faixa | Decisão | Clientes | PD média | Score médio | Taxa | Limite médio aprovado |
|---|---|---|---|---|---|---|
| A | Aprovado | 1.191 | 0,077 | 923 | 1,99 % | 310.286 |
| B | Aprovado | 909 | 0,163 | 837 | 2,99 % | 144.343 |
| C | Aprovado com restrição | 263 | 0,266 | 734 | 4,49 % | 86.875 |
| D | Recusado | 637 | 0,564 | 436 | — | 0 |

Taxa de aprovação do lote: **78,8 %** (2.100 aprovados + 263 com restrição, de 3.000). Limite total atual NT\$ 503,6 mi → aprovado NT\$ 523,6 mi (+4,0 %, valores do dataset original em dólares taiwaneses novos).

### 7.2 A política separa bem o risco?

Cruzando a faixa atribuída com a inadimplência que de fato ocorreu (6.000 clientes):

| Faixa | Clientes | Inadimplência observada |
|---|---|---|
| A | 2.343 | **4,5 %** |
| B | 1.873 | **15,9 %** |
| C | 553 | **34,2 %** |
| D | 1.231 | **58,9 %** |
| Base inteira | 6.000 | 22,0 % |

A inadimplência cresce de forma monotônica com a faixa, de 4,5 % a 58,9 %, uma separação de ~13× entre a melhor e a pior faixa.

> **Ressalva importante.** Estes 6.000 clientes também fazem parte da base de treino do modelo; a tabela acima é, portanto, uma medida *in-sample* e tende a ser otimista. A medida fora da amostra são as métricas da seção 6.2 (hold-out de 20 %). Em produção, o modelo pontuaria **novos solicitantes**, e essa tabela precisaria ser recalculada sobre clientes que ele nunca viu.

---

## 8. Requisitos do trabalho e evidências

| Requisito | Como foi atendido | Evidência |
|---|---|---|
| **Agendamento** | `schedule="@daily"`; a primeira execução dispara sozinha ao subir a stack | Run `scheduled__2026-12-15` concluída em ≈ 17 s |
| **Resiliência** | `retries=3`, backoff exponencial, callbacks de retry e falha | §9.2: evento `RETRY` às 11:39:21 UTC, sucesso às 11:39:50 UTC |
| **Idempotência** | UPSERT por chave composta em todas as tabelas; treino reaproveitado no MLflow | §9.3: 3.000 linhas antes e depois; registry segue com 2 versões |
| **Modularidade** | DAG fina em `dags/` (`TaskGroup` + Connection `credit_db`); regras de negócio em `src/` | 16 testes unitários cobrindo política, Silver, features, hash de treino e integridade da DAG |
| **Persistência** | Postgres (Medalhão + auditoria) e MLflow (métricas, artefatos, Registry) | Volumes `pgdata` e `mlflow-artifacts` |
| **Observabilidade** | UI do Airflow, UI do MLflow e `gold.pipeline_audit_log` | Trilha completa de eventos `SUCCESS` e `RETRY` registrados em Postgres |
| **Docker** | Tudo sobe com `docker compose up --build`; não é preciso `.env` | Stack saudável em ≈ 25 s |

---

## 9. Experimentos de validação

Todos foram feitos sobre um ambiente recém-criado (`docker compose down -v` e `up -d`).

### 9.1 Execução inicial (agendada)

A DAG disparou sozinha para `2026-12-15` (lote 5, 3.000 clientes) e concluiu as 6 tarefas em ≈ 17 s, registrando a versão 1 do modelo (Regressão Logística, AUC 0,729).

### 9.2 Incrementalidade e resiliência

Disparo manual para `2026-12-16` (lote 6) com `simulate_transient_failure = true`:

| Hora (UTC) | Tarefa | Status | Tentativa | Linhas |
|---|---|---|---|---|
| 11:39:21 | `ingest_bronze` | **RETRY** | 1 | — |
| 11:39:50 | `ingest_bronze` | SUCCESS | 2 | 3.000 |
| 11:39:51 | `transform_silver` | SUCCESS | 1 | 3.000 |
| 11:39:53 | `build_features` | SUCCESS | 1 | 3.000 |
| 11:40:01 | `train_models` | SUCCESS | 1 | **6.000** |
| 11:40:03 | `score_and_offer` | SUCCESS | 1 | 3.000 |
| 11:40:04 | `validate_outputs` | SUCCESS | 1 | 3.000 |

A tarefa falhou, esperou o delay de retry (≈ 29 s com escalonamento) e se recuperou sozinha. O treino passou de 3.000 para 6.000 clientes (acumulado) e o MLflow ganhou a versão 2 (Random Forest, AUC 0,769), que assumiu o `@champion`.

### 9.3 Idempotência

Reexecução de `2026-12-15` (uma data **anterior** ao campeão atual, ou seja, um backfill — revalidada inclusive em 2026-12-17 com `simulate_transient_failure = true`):

| | Antes | Depois |
|---|---|---|
| `gold.credit_offers` de 12-15 | 3.000 linhas · 3.000 clientes únicos | 3.000 linhas · 3.000 clientes únicos |
| `updated_at` das ofertas de 12-15 | 11:36:29 UTC (execução inicial) | Atualizado a cada reprocesso (11:42:32 → 14:35:56 UTC) |
| Runs no MLflow | 6 | 6 |
| Versões no Registry | 2 (v1, v2) | 2 (v1, v2) |
| `@champion` | v2 | v2 (não foi rebaixado) |

Nos logs, a tarefa `train_models` registrou: *"Treino já existente para ds=2026-12-15 (3000 clientes): versão 1 reaproveitada."*

### 9.4 Defeitos encontrados na validação e corrigidos

A primeira rodada de testes expôs dois problemas que os testes unitários não pegavam. Ambos foram corrigidos antes das medições acima.

| # | Problema | Causa | Correção |
|---|---|---|---|
| 1 | Reexecutar um dia criava novas runs e novas versões no Registry (v3, v4). Pior: o reprocesso, treinado com apenas 3.000 clientes, **tomou o `@champion`** do modelo treinado com 6.000. | O UPSERT cobria só o Postgres. O MLflow é *append-only* e a regra de promoção comparava AUCs de amostras diferentes. | Treino idempotente por `(training_reference_date, training_rows, training_data_hash)` e proteção contra backfill na promoção. |
| 2 | `updated_at` não mudava ao reprocessar, apesar de o dado ser regravado. | O `ON CONFLICT DO UPDATE` só atualizava as colunas presentes no DataFrame. | O UPSERT passou a definir `updated_at = now()` nas tabelas que têm essa coluna. |

---

## 10. Decisões técnicas

| Decisão | Alternativa descartada | Justificativa |
|---|---|---|
| **Airflow (`@daily` + `TaskGroup`)** | Prefect | O problema é **batch agendado** com reprocessamento por data (`ds`) e backfills idempotentes, caso de uso central do Airflow (enquanto Prefect brilha mais em fluxos *event-driven*). Os `TaskGroup`s organizam visualmente ETL e MLOps na UI. |
| **Connection `credit_db` na DAG** | Senha fixa em código / Hook dentro de `src/` | Credencial centralizada na Connection `credit_db` (UI do Airflow, criptografada com Fernet) resolvida pela DAG, mantendo `src/` 100% em Python puro e testável via `unittest`. |
| **`LocalExecutor`** | Celery / Kubernetes | Dá paralelismo real sem Redis ou workers extras. A escala do projeto não justifica mais infraestrutura. |
| **UPSERT por chave composta** | `APPEND` ou `TRUNCATE` | `APPEND` duplicaria dados; `TRUNCATE` apagaria o histórico das outras datas. |
| **Treino idempotente no MLflow** | Criar uma run a cada execução | Evita poluir o Registry com versões idênticas e mantém a rastreabilidade (uma versão = uma data + uma base). |
| **Sem `class_weight="balanced"`** | Balanceamento de classes | Distorce `predict_proba` e quebra os limiares da política (0,12 / 0,22 / 0,35). Preservar a calibração importa mais que o recall em 0,5. |
| **Faixas de PD em vez de limiar único** | Classificador binário a 0,5 | Permite graduar limite e taxa por risco, como um banco real. |
| **`mlflow-skinny` no Airflow, `mlflow` completo no servidor** | `mlflow` completo nos dois | O cliente leve evita conflitos de dependência com o Airflow; o servidor precisa do pacote completo. |
| **CSV versionado no repositório** | Download em tempo de execução | Reprodutibilidade offline para o avaliador. |
| **Portas 5001 e 5433 no host** | 5000 e 5432 | Evitam conflito com o AirPlay Receiver (macOS) e com um Postgres local. |

---

## 11. Limitações e trabalhos futuros

1. **Treino e score sobre os mesmos clientes.** O pipeline pontua clientes que também estão na base de treino. Em produção, o score seria de novos solicitantes, e a avaliação deveria usar validação temporal (*out-of-time*).
2. **Chegada de dados simulada.** O dataset é estático (2005, Taiwan); os "lotes diários" são partições dele, não dados novos de verdade. Os valores são NT\$, e o relatório os exibe como números sem conversão cambial.
3. **Política de crédito didática.** Faixas, multiplicadores e taxas são ilustrativos, sem custo de capital, perda esperada nem regulação (por exemplo, explicabilidade de decisão).
4. **Sem monitoramento de *drift*.** Um próximo passo natural é detectar mudança na distribuição dos dados de entrada/predições e acionar re-treino automático quando limites configurados forem violados.
5. **Atributo sensível.** `sex`, `education` e `marriage` entram no modelo. Em um contexto real de crédito isso exigiria uma análise de viés e justiça, e provavelmente a remoção desses atributos.
6. **Segredos em produção.** A Connection `credit_db` já tira a senha do código da DAG no Airflow (criptografada via Fernet); em produção real, as variáveis de ambiente e o cofre iriam para um *secrets backend* dedicado (Vault / Cloud Secrets Manager).

---

## 12. Como reproduzir

```bash
git clone https://github.com/adelazarini/worklow-final.git
cd worklow-final
docker compose up --build        # não precisa de .env
```

| Serviço | Endereço |
|---|---|
| Airflow | <http://localhost:8080> (`admin` / `admin`) |
| MLflow | <http://localhost:5001> |
| Postgres | `localhost:5433` (`credit` / `credit` · banco `credit`) |

A DAG dispara sozinha ao subir. Para testes: `docker compose exec airflow-scheduler python -m unittest discover -s tests -v`. Para recomeçar do zero: `docker compose down -v`.

---

## Apêndice A — Consultas para reproduzir as evidências

```bash
# Contagem por data (idempotência)
docker compose exec postgres psql -U credit -d credit -c \
 "SELECT reference_date, COUNT(*) AS linhas, COUNT(DISTINCT customer_id) AS unicos, MAX(updated_at) FROM gold.credit_offers GROUP BY 1 ORDER BY 1;"

# Resumo por lote
docker compose exec postgres psql -U credit -d credit -c "SELECT * FROM gold.offer_batch_summary ORDER BY 1;"

# Trilha de auditoria (retry)
docker compose exec postgres psql -U credit -d credit -c \
 "SELECT reference_date, task_id, status, try_number, rows_affected, logged_at FROM gold.pipeline_audit_log ORDER BY id;"

# Separação de risco observada
docker compose exec postgres psql -U credit -d credit -c \
 "SELECT o.risk_band, COUNT(*) AS clientes, ROUND(AVG(f.default_payment_next_month)::numeric,4) AS inadimplencia FROM gold.credit_offers o JOIN gold.customer_features f USING (customer_id, reference_date) GROUP BY 1 ORDER BY 1;"
```

Disparo com falha simulada (CLI equivalente ao botão da UI):

```bash
docker compose exec airflow-scheduler airflow dags trigger \
  -e "2026-12-16T03:00:00+00:00" -c '{"simulate_transient_failure": true}' credit_offer_pipeline
```
