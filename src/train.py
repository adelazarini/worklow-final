"""Treinamento comparativo de modelos, rastreamento no MLflow e Model Registry."""
from __future__ import annotations

import hashlib
import logging
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CHAMPION_ALIAS,
    MIN_TRAINING_ROWS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    REGISTERED_MODEL_NAME,
    TARGET_COLUMN,
)
from src.db import get_engine, read_sql_df
from src.features import prepare_model_features

log = logging.getLogger(__name__)


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def _candidate_estimators() -> dict[str, tuple[object, dict]]:
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=1000, C=1.0, random_state=42),
            {"C": 1.0, "max_iter": 1000, "model_family": "linear"},
        ),
        "random_forest": (
            RandomForestClassifier(
                n_estimators=160,
                max_depth=10,
                min_samples_leaf=20,
                random_state=42,
                n_jobs=-1,
            ),
            {"n_estimators": 160, "max_depth": 10, "min_samples_leaf": 20, "model_family": "bagging"},
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(
                max_iter=160,
                max_depth=5,
                learning_rate=0.06,
                min_samples_leaf=30,
                l2_regularization=1.0,
                random_state=42,
            ),
            {
                "max_iter": 160,
                "max_depth": 5,
                "learning_rate": 0.06,
                "min_samples_leaf": 30,
                "model_family": "boosting",
            },
        ),
    }


def _compute_metrics(y_true: pd.Series, y_prob: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ks_stat = float(np.max(np.abs(tpr - fpr)))
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "ks_statistic": round(ks_stat, 5),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 5),
    }


def _save_diagnostic_plots(
    y_true: pd.Series, y_prob: np.ndarray, model_name: str, out_dir: Path
) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(fpr, tpr, label=f"{model_name} (AUC = {auc_val:.4f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Curva ROC - Risco de Inadimplência")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curve.png", dpi=120)
    plt.close(fig)

    cm = confusion_matrix(y_true, (y_prob >= 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Adimplente", "Inadimplente"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(f"Matriz de Confusão - {model_name}")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.hist(y_prob[y_true == 0], bins=25, alpha=0.6, label="Adimplentes (0)", density=True)
    ax.hist(y_prob[y_true == 1], bins=25, alpha=0.6, label="Inadimplentes (1)", density=True)
    ax.set_xlabel("Probabilidade de Default (PD)")
    ax.set_ylabel("Densidade")
    ax.set_title(f"Distribuição de PD - {model_name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "pd_distribution.png", dpi=120)
    plt.close(fig)


def _compute_training_hash(df: pd.DataFrame) -> str:
    """Calcula hash SHA-256 determinístico dos dados de treino."""
    hash_cols = ["customer_id", "reference_date", *MODEL_FEATURES, TARGET_COLUMN]
    ordered = df[hash_cols].copy()
    ordered["reference_date"] = ordered["reference_date"].astype(str)
    ordered = ordered.sort_values(["reference_date", "customer_id"]).reset_index(drop=True)
    for col in NUMERIC_FEATURES:
        ordered[col] = ordered[col].astype(float)
    for col in ["customer_id", *CATEGORICAL_FEATURES, TARGET_COLUMN]:
        ordered[col] = ordered[col].astype(int)
    row_hashes = pd.util.hash_pandas_object(ordered, index=False).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()[:16]


def _find_existing_training(
    client: MlflowClient,
    reference_date: str,
    total_rows: int,
    data_hash: str | None = None,
):
    """Retorna a versão registrada para (reference_date, total_rows, data_hash), se já existir.

    É o que torna o treino idempotente: reexecutar o mesmo dia, com a mesma base,
    não cria novas runs nem novas versões no Model Registry.
    """
    for mv in client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'"):
        tags = mv.tags or {}
        if (
            tags.get("training_reference_date") != reference_date
            or tags.get("training_rows") != str(total_rows)
        ):
            continue
        tagged_hash = tags.get("training_data_hash")
        if data_hash is not None and tagged_hash is not None and tagged_hash != data_hash:
            continue
        return mv
    return None


def _promote_champion_if_eligible(
    client: MlflowClient,
    best_run: dict,
    reference_date: str,
    total_rows: int,
    data_hash: str | None = None,
) -> dict:
    model_uri = f"runs:/{best_run['run_id']}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)
    client.set_model_version_tag(
        REGISTERED_MODEL_NAME, mv.version, "training_reference_date", reference_date
    )
    client.set_model_version_tag(
        REGISTERED_MODEL_NAME, mv.version, "training_rows", str(total_rows)
    )
    if data_hash is not None:
        client.set_model_version_tag(
            REGISTERED_MODEL_NAME, mv.version, "training_data_hash", data_hash
        )

    prev_auc: float | None = None
    prev_rows = 0
    champ_reference_date: str | None = None
    try:
        current_champ = client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME, CHAMPION_ALIAS
        )
        champ_run = client.get_run(current_champ.run_id)
        prev_auc = champ_run.data.metrics.get("roc_auc")
        prev_rows = int(champ_run.data.params.get("total_rows", 0))
        champ_reference_date = champ_run.data.params.get("reference_date")
    except Exception:
        current_champ = None

    # Um backfill (data anterior à do campeão atual) nunca derruba o campeão:
    # ele foi treinado com menos dados e validado em outra amostra.
    is_backfill = (
        champ_reference_date is not None and reference_date < champ_reference_date
    )
    should_promote = current_champ is None or (
        not is_backfill
        and (
            prev_auc is None
            or best_run["metrics"]["roc_auc"] >= prev_auc
            or total_rows > prev_rows
        )
    )

    if should_promote:
        client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias=CHAMPION_ALIAS,
            version=mv.version,
        )
        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=mv.version,
            key="promoted_reference_date",
            value=reference_date,
        )
        active_version = mv.version
        active_run_id = best_run["run_id"]
        promoted = True
    else:
        active_version = current_champ.version
        active_run_id = current_champ.run_id
        promoted = False

    return {
        "registered_version": str(mv.version),
        "champion_version": str(active_version),
        "champion_run_id": active_run_id,
        "promoted_to_champion": promoted,
        "skipped_backfill": bool(is_backfill and not promoted),
        "idempotent_skip": False,
    }


def train_and_register_models(
    reference_date: str,
    *,
    db_uri: str | None = None,
    tracking_uri: str | None = None,
) -> dict:
    """Treina 3 famílias de modelos em gold.customer_features e atualiza o MLflow Registry."""
    engine = get_engine(db_uri)
    df = read_sql_df(
        engine,
        """
        SELECT *
        FROM gold.customer_features
        WHERE reference_date <= :reference_date
        ORDER BY reference_date ASC, customer_id ASC
        """,
        params={"reference_date": reference_date},
    )
    if df.empty:
        raise ValueError(f"Sem dados em gold.customer_features até {reference_date}.")

    # Mantém a fotografia mais recente por cliente caso lotes tenham dado a volta
    df = df.drop_duplicates(subset=["customer_id"], keep="last").reset_index(drop=True)
    if len(df) < MIN_TRAINING_ROWS:
        raise ValueError(
            f"Amostra insuficiente para treino ({len(df)} < {MIN_TRAINING_ROWS})."
        )

    X = prepare_model_features(df)
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    resolved_tracking_uri = tracking_uri or MLFLOW_TRACKING_URI
    mlflow.set_tracking_uri(resolved_tracking_uri)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=resolved_tracking_uri)

    data_hash = _compute_training_hash(df)

    # Idempotência no MLflow: mesma data + tamanho + hash dos dados => reaproveita o resultado.
    existing = _find_existing_training(client, reference_date, len(df), data_hash=data_hash)
    if existing is not None:
        existing_run = client.get_run(existing.run_id)
        try:
            champion = client.get_model_version_by_alias(
                REGISTERED_MODEL_NAME, CHAMPION_ALIAS
            )
            champion_version, champion_run_id = str(champion.version), champion.run_id
        except Exception:
            champion_version, champion_run_id = str(existing.version), existing.run_id
        log.info(
            "Treino já existente para ds=%s (%d clientes): versão %s reaproveitada.",
            reference_date,
            len(df),
            existing.version,
        )
        return {
            "reference_date": reference_date,
            "total_training_customers": len(df),
            "best_model_name": existing_run.data.params.get("model_name"),
            "best_run_id": existing.run_id,
            "best_roc_auc": existing_run.data.metrics.get("roc_auc"),
            "best_ks": existing_run.data.metrics.get("ks_statistic"),
            "training_data_hash": data_hash,
            "registered_version": str(existing.version),
            "champion_version": champion_version,
            "champion_run_id": champion_run_id,
            "promoted_to_champion": False,
            "skipped_backfill": False,
            "idempotent_skip": True,
        }

    results = []
    for model_name, (estimator, model_params) in _candidate_estimators().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_prob = pipeline.predict_proba(X_val)[:, 1]
        metrics = _compute_metrics(y_val, y_prob)
        signature = infer_signature(X_val.head(5), y_prob[:5])

        with mlflow.start_run(run_name=f"{model_name}_{reference_date}") as run:
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "reference_date": reference_date,
                    "total_rows": len(df),
                    "training_data_hash": data_hash,
                    "train_rows": len(X_train),
                    "val_rows": len(X_val),
                    "positive_rate": round(float(y.mean()), 4),
                    **model_params,
                }
            )
            mlflow.log_metrics(metrics)

            with tempfile.TemporaryDirectory() as tmpdir:
                plot_dir = Path(tmpdir)
                _save_diagnostic_plots(y_val, y_prob, model_name, plot_dir)
                mlflow.log_artifacts(str(plot_dir), artifact_path="plots")

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                signature=signature,
                input_example=X_val.head(3),
            )

            results.append(
                {
                    "model_name": model_name,
                    "run_id": run.info.run_id,
                    "metrics": metrics,
                }
            )
            log.info("Treinado %s -> roc_auc=%.4f, ks=%.4f", model_name, metrics["roc_auc"], metrics["ks_statistic"])

    best = max(results, key=lambda r: (r["metrics"]["roc_auc"], -r["metrics"]["brier_score"]))
    registry_info = _promote_champion_if_eligible(
        client=client,
        best_run=best,
        reference_date=reference_date,
        total_rows=len(df),
        data_hash=data_hash,
    )

    return {
        "reference_date": reference_date,
        "total_training_customers": len(df),
        "training_data_hash": data_hash,
        "best_model_name": best["model_name"],
        "best_run_id": best["run_id"],
        "best_roc_auc": best["metrics"]["roc_auc"],
        "best_ks": best["metrics"]["ks_statistic"],
        **registry_info,
    }
