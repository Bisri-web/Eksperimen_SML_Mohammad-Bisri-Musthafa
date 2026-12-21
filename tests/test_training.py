"""Test untuk pipeline training model."""
from __future__ import annotations

import json

import joblib
import pandas as pd


def _prepare_feature_data(automate_module, sample_raw_df, tmp_path):
    cleaned = automate_module.validate_data(sample_raw_df)
    results = automate_module.preprocess_data(cleaned, test_size=0.2, random_state=42)
    out = tmp_path / "processed"
    automate_module.save_data(results, out)
    return out


def test_compute_reference_stats_handles_zero_std(pipeline_module):
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "konstan": [5.0, 5.0, 5.0]})
    stats = pipeline_module.compute_reference_stats(df)

    assert stats["feature_names"] == ["a", "konstan"]
    assert stats["trained_rows"] == 3
    assert stats["std"][1] == 1.0
    assert stats["mean"][1] == 5.0


def test_run_training_creates_artifacts_and_metrics(
    pipeline_module, automate_module, sample_raw_df, tmp_path
):
    processed_dir = _prepare_feature_data(automate_module, sample_raw_df, tmp_path)
    artifacts_dir = tmp_path / "artifacts"

    summary = pipeline_module.run_training(
        test_dir=processed_dir,
        artifacts_dir=artifacts_dir,
        use_mlflow=False,
    )

    assert set(summary["metrics"]) == {
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
    }
    for metrics in summary["metrics"].values():
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            assert 0.0 <= metrics[key] <= 1.0
        assert set(metrics["confusion_matrix"]) == {
            "true_negative",
            "false_positive",
            "false_negative",
            "true_positive",
        }

    best = summary["best_model"]
    assert best == max(
        summary["metrics"], key=lambda name: summary["metrics"][name]["roc_auc"]
    )

    for filename in (
        "model.joblib",
        "preprocessor.joblib",
        "metrics.json",
        "reference_stats.json",
    ):
        assert (artifacts_dir / filename).is_file()

    metrics_json = json.loads((artifacts_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_json["best_model"] == best
    assert metrics_json["selection_metric"] == "roc_auc"

    stats = json.loads((artifacts_dir / "reference_stats.json").read_text(encoding="utf-8"))
    assert stats["trained_rows"] == 128
    assert len(stats["mean"]) == len(stats["std"]) == len(stats["feature_names"])

    model = joblib.load(artifacts_dir / "model.joblib")
    assert hasattr(model, "predict")


def test_load_splits_reports_missing_files(pipeline_module, tmp_path):
    try:
        pipeline_module.load_splits(tmp_path)
    except FileNotFoundError as exc:
        assert "X_train.csv" in str(exc)
    else:
        raise AssertionError("load_splits seharusnya gagal saat file tidak lengkap")
