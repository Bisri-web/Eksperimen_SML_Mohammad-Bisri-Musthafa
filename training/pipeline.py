"""Pipeline training model Telco Customer Churn.

Modul ini melatih beberapa kandidat model pada data hasil preprocessing,
mengevaluasi metrik pada data test, memilih model terbaik, lalu menyimpan
artefak model, metrik, dan statistik referensi untuk monitoring drift.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

RANDOM_STATE = 42
DEFAULT_TEST_DIR = Path("preprocessing/Telco-Customer-Churn_preprocessing")
DEFAULT_ARTIFACTS_DIR = Path("artifacts")
SELECTION_METRIC = "roc_auc"


def load_splits(
    test_dir: str | Path = DEFAULT_TEST_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Memuat data train/test hasil preprocessing."""
    base = Path(test_dir)
    required = ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]
    missing = [name for name in required if not (base / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"File hasil preprocessing tidak ditemukan di {base}: {', '.join(missing)}. "
            "Jalankan preprocessing terlebih dahulu."
        )

    X_train = pd.read_csv(base / "X_train.csv")
    X_test = pd.read_csv(base / "X_test.csv")
    y_train = pd.read_csv(base / "y_train.csv")["Churn"].astype(int)
    y_test = pd.read_csv(base / "y_test.csv")["Churn"].astype(int)

    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError("Jumlah baris fitur dan target tidak konsisten.")
    return X_train, X_test, y_train, y_test


def build_models() -> dict[str, Any]:
    """Kandidat model yang akan dibandingkan."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000, random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced",
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE
        ),
    }


def evaluate_model(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    """Menghitung metrik klasifikasi pada data test."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "test_rows": int(len(y_test)),
    }
    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    metrics["confusion_matrix"] = {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
    return metrics


def compute_reference_stats(X_train: pd.DataFrame) -> dict[str, Any]:
    """Statistik referensi fitur train untuk perhitungan drift saat serving."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0, ddof=0).replace(0, 1.0).fillna(1.0)
    return {
        "feature_names": X_train.columns.tolist(),
        "mean": [float(v) for v in mean.tolist()],
        "std": [float(v) for v in std.tolist()],
        "trained_rows": int(len(X_train)),
        "z_threshold": 4.0,
        "drift_alert_threshold": 0.2,
    }


def train_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[str, dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Melatih semua kandidat model dan mengembalikan hasil evaluasinya."""
    models = build_models()
    fitted: dict[str, Any] = {}
    results: dict[str, dict[str, Any]] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        results[name] = evaluate_model(model, X_test, y_test)

    best_name = max(results, key=lambda name: results[name][SELECTION_METRIC])
    params_by_model = {
        name: {k: v for k, v in model.get_params().items() if isinstance(v, (int, float, str, bool, type(None)))}
        for name, model in models.items()
    }
    return best_name, fitted, results, params_by_model


def _mlflow_log_model(model: Any) -> None:
    import mlflow

    major = int(mlflow.__version__.split(".")[0])
    if major >= 3:
        mlflow.sklearn.log_model(
            model, name="model", serialization_format="cloudpickle"
        )
    else:
        mlflow.sklearn.log_model(
            model, artifact_path="model", serialization_format="cloudpickle"
        )


def log_to_mlflow(
    best_name: str,
    fitted_models: dict[str, Any],
    results: dict[str, dict[str, Any]],
    params_by_model: dict[str, dict[str, Any]],
    tracking_uri: str,
) -> str | None:
    """Mencatat seluruh eksperimen training ke MLflow (best-effort)."""
    try:
        import mlflow
    except ImportError:
        print("MLflow tidak terpasang; pencatatan eksperimen dilewati.")
        return None

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("telco-customer-churn")

    for name, metrics in results.items():
        flat_metrics = {
            k: v
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and k != "test_rows"
        }
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"model_name": name, "is_best_model": str(name == best_name)})
            mlflow.log_params(params_by_model[name])
            mlflow.log_metrics(flat_metrics)
            _mlflow_log_model(fitted_models[name])

    with mlflow.start_run(run_name=f"best_{best_name}"):
        best_metrics = {
            k: v
            for k, v in results[best_name].items()
            if isinstance(v, (int, float)) and k != "test_rows"
        }
        mlflow.set_tags({"model_name": best_name, "is_best_model": "True"})
        mlflow.log_params(params_by_model[best_name])
        mlflow.log_metrics(best_metrics)
        mlflow.set_tag("selection_metric", SELECTION_METRIC)
        run = mlflow.active_run()
        return run.info.run_id if run else None


def save_artifacts(
    artifacts_dir: str | Path,
    best_name: str,
    best_model: Any,
    results: dict[str, dict[str, Any]],
    reference_stats: dict[str, Any],
    preprocessor_path: str | Path,
    mlflow_run_id: str | None = None,
) -> Path:
    """Menyimpan model terbaik, metrik, statistik referensi, dan preprocessor."""
    out = Path(artifacts_dir)
    out.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, out / "model.joblib")
    pre = Path(preprocessor_path)
    if pre.is_file():
        shutil.copy2(pre, out / "preprocessor.joblib")
    else:
        raise FileNotFoundError(f"Preprocessor tidak ditemukan: {pre}")

    (out / "reference_stats.json").write_text(
        json.dumps(reference_stats, indent=2), encoding="utf-8"
    )

    summary = {
        "best_model": best_name,
        "selection_metric": SELECTION_METRIC,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "mlflow_run_id": mlflow_run_id,
        "metrics": results,
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out


def run_training(
    test_dir: str | Path = DEFAULT_TEST_DIR,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    preprocessor_path: str | Path | None = None,
    tracking_uri: str = "sqlite:///mlflow.db",
    use_mlflow: bool = True,
) -> dict[str, Any]:
    """Menjalankan seluruh alur training dan pengembalian ringkasan hasil."""
    base = Path(test_dir)
    pre = Path(preprocessor_path) if preprocessor_path else base / "preprocessor.joblib"

    X_train, X_test, y_train, y_test = load_splits(base)
    best_name, fitted, results, params_by_model = train_models(
        X_train, X_test, y_train, y_test
    )
    reference_stats = compute_reference_stats(X_train)

    mlflow_run_id = None
    if use_mlflow:
        mlflow_run_id = log_to_mlflow(
            best_name, fitted, results, params_by_model, tracking_uri
        )

    save_artifacts(
        artifacts_dir,
        best_name,
        fitted[best_name],
        results,
        reference_stats,
        pre,
        mlflow_run_id=mlflow_run_id,
    )

    print(f"Model terbaik: {best_name}")
    for name, metrics in results.items():
        print(
            f"  {name}: accuracy={metrics['accuracy']:.4f} "
            f"f1={metrics['f1']:.4f} roc_auc={metrics.get('roc_auc', float('nan')):.4f}"
        )
    print(f"Artefak disimpan di: {Path(artifacts_dir).resolve()}")
    return {
        "best_model": best_name,
        "metrics": results,
        "reference_stats": reference_stats,
        "mlflow_run_id": mlflow_run_id,
    }
