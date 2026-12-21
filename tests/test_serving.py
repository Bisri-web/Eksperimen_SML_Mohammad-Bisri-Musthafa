"""Test untuk layanan prediksi, monitoring, dan logging."""
from __future__ import annotations

import json
import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient

from serving.app import create_app
from serving.monitoring import DriftMonitor, JsonFormatter, setup_logging


@pytest.fixture(scope="session")
def artifacts_dir(
    tmp_path_factory,
    pipeline_module,
    automate_module,
    sample_raw_df,
):
    base = tmp_path_factory.mktemp("artifacts")
    cleaned = automate_module.validate_data(sample_raw_df)
    results = automate_module.preprocess_data(cleaned, test_size=0.2, random_state=42)
    processed = base / "processed"
    automate_module.save_data(results, processed)
    artifacts = base / "artifacts"
    pipeline_module.run_training(
        test_dir=processed, artifacts_dir=artifacts, use_mlflow=False
    )
    return artifacts


@pytest.fixture(scope="session")
def client(artifacts_dir, tmp_path_factory):
    logs_dir = tmp_path_factory.mktemp("logs")
    app = create_app(artifacts_dir=artifacts_dir, log_dir=logs_dir)
    with TestClient(app) as test_client:
        yield test_client


VALID_PAYLOAD = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "One year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Mailed check",
    "MonthlyCharges": 50.5,
    "TotalCharges": "606.0",
}


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] in {
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
    }


def test_predict_endpoint_returns_valid_prediction(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()

    assert body["churn_prediction"] in (0, 1)
    assert body["churn_label"] in ("Yes", "No")
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert 0.0 <= body["drift_score"] <= 1.0
    assert body["drift_detected"] is False
    assert body["request_id"]
    assert response.headers.get("X-Request-ID") == body["request_id"]


def test_predict_accepts_blank_total_charges(client):
    payload = dict(VALID_PAYLOAD, TotalCharges=" ")
    response = client.post("/predict", json=payload)
    assert response.status_code == 200


def test_predict_rejects_invalid_payload(client):
    missing = {k: v for k, v in VALID_PAYLOAD.items() if k != "tenure"}
    assert client.post("/predict", json=missing).status_code == 422

    extra = dict(VALID_PAYLOAD, customerID="123")
    assert client.post("/predict", json=extra).status_code == 422

    invalid = dict(VALID_PAYLOAD, TotalCharges="bukan-angka")
    assert client.post("/predict", json=invalid).status_code == 422


def test_metrics_endpoint_exposes_prometheus_metrics(client):
    client.post("/predict", json=VALID_PAYLOAD)
    response = client.get("/metrics")
    assert response.status_code == 200
    text = response.text

    assert "telco_churn_predictions_total" in text
    assert "telco_churn_prediction_latency_seconds" in text
    assert "telco_churn_feature_drift_score" in text
    assert "telco_churn_feature_drift_detected" in text


def test_prediction_is_logged_as_json(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    request_id = response.json()["request_id"]

    log_file = client.app.state.logger.handlers[-1].baseFilename
    lines = [json.loads(line) for line in open(log_file, encoding="utf-8") if line.strip()]
    prediction_logs = [
        entry
        for entry in lines
        if entry.get("event") == "prediction" and entry.get("request_id") == request_id
    ]
    assert prediction_logs
    assert prediction_logs[0]["churn_label"] in ("Yes", "No")


def test_drift_monitor_detects_shifted_features():
    stats = {
        "feature_names": ["f1", "f2"],
        "mean": [0.0, 0.0],
        "std": [1.0, 1.0],
        "z_threshold": 4.0,
        "drift_alert_threshold": 0.2,
    }
    monitor = DriftMonitor(stats)

    normal_score, normal_drift = monitor.observe(np.array([[0.5, -0.5]]))
    assert normal_score == 0.0
    assert normal_drift is False

    shifted_score, shifted_drift = monitor.observe(np.array([[10.0, 10.0]]))
    assert shifted_score > 0.2
    assert shifted_drift is True

    with pytest.raises(ValueError, match="Jumlah fitur tidak cocok"):
        monitor.observe(np.array([[1.0, 2.0, 3.0]]))


def test_json_formatter_and_file_logging(tmp_path):
    logger = setup_logging(log_dir=tmp_path, logger_name="telco_churn_test")
    logger.info(
        "prediction",
        extra={"event_data": {"event": "prediction", "request_id": "abc"}},
    )
    for handler in logger.handlers:
        handler.flush()

    content = (tmp_path / "app.log").read_text(encoding="utf-8").strip()
    entry = json.loads(content.splitlines()[-1])
    assert entry["message"] == "prediction"
    assert entry["level"] == "INFO"
    assert entry["event"] == "prediction"
    assert entry["request_id"] == "abc"
    assert "timestamp" in entry

    formatter = JsonFormatter()
    record = logging.LogRecord(
        "telco_churn", logging.WARNING, __file__, 1, "drift", (), None
    )
    record.event_data = {"drift_score": 0.5}
    parsed = json.loads(formatter.format(record))
    assert parsed["level"] == "WARNING"
    assert parsed["drift_score"] == 0.5
