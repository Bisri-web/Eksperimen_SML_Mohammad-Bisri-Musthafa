"""REST API prediksi Telco Customer Churn dengan monitoring dan logging.

Menjalankan secara lokal:
    uvicorn serving.app:app --host 0.0.0.0 --port 8000

Endpoint:
    GET  /health   -> status layanan
    POST /predict  -> prediksi churn dari fitur pelanggan mentah
    GET  /metrics  -> metrik Prometheus
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from serving.monitoring import DriftMonitor, setup_logging

REPO_ROOT = Path(__file__).resolve().parents[1]

logger = logging.getLogger("telco_churn")

# Metrik Prometheus (didaftarkan sekali saat modul diimpor)
PREDICTIONS_TOTAL = Counter(
    "telco_churn_predictions_total",
    "Total prediksi churn berdasarkan kelas hasil prediksi",
    ["predicted_class"],
)
PREDICTION_ERRORS_TOTAL = Counter(
    "telco_churn_prediction_errors_total",
    "Total error saat menjalankan prediksi",
)
PREDICTION_LATENCY_SECONDS = Histogram(
    "telco_churn_prediction_latency_seconds",
    "Durasi proses prediksi dalam detik",
)
FEATURE_DRIFT_SCORE = Gauge(
    "telco_churn_feature_drift_score",
    "Skor drift fitur (rata-rata proporsi fitur yang menyimpang)",
)
FEATURE_DRIFT_DETECTED = Gauge(
    "telco_churn_feature_drift_detected",
    "1 jika drift fitur terdeteksi, 0 jika tidak",
)


class CustomerFeatures(BaseModel):
    """Payload fitur pelanggan mentah (tanpa customerID dan Churn)."""

    model_config = ConfigDict(extra="forbid")

    gender: str = Field(json_schema_extra={"examples": ["Female"]})
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0, le=100)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = None

    @field_validator("TotalCharges", mode="before")
    @classmethod
    def parse_total_charges(cls, value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        text = str(value).strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError as exc:
            raise ValueError("TotalCharges harus berupa angka atau kosong") from exc


class PredictionResponse(BaseModel):
    request_id: str
    churn_prediction: int
    churn_label: str
    churn_probability: float
    model_name: str
    drift_score: float
    drift_detected: bool


def create_app(
    artifacts_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
) -> FastAPI:
    """Membuat aplikasi FastAPI dengan artefak model dari folder tertentu."""
    art_dir = Path(artifacts_dir or os.getenv("ARTIFACTS_DIR", REPO_ROOT / "artifacts"))
    logs_path = Path(log_dir or os.getenv("LOG_DIR", REPO_ROOT / "logs"))

    model_path = art_dir / "model.joblib"
    preprocessor_path = art_dir / "preprocessor.joblib"
    reference_path = art_dir / "reference_stats.json"
    metrics_path = art_dir / "metrics.json"

    for path in (model_path, preprocessor_path, reference_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Artefak tidak ditemukan: {path}. Jalankan training terlebih dahulu."
            )

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    reference_stats = json.loads(reference_path.read_text(encoding="utf-8"))
    model_name = "unknown"
    if metrics_path.is_file():
        model_name = json.loads(metrics_path.read_text(encoding="utf-8")).get(
            "best_model", "unknown"
        )

    app_logger = setup_logging(logs_path)
    drift_monitor = DriftMonitor(reference_stats)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        app_logger.info(
            "startup",
            extra={
                "event_data": {
                    "event": "startup",
                    "model_name": model_name,
                    "model_path": str(model_path),
                    "trained_rows": reference_stats.get("trained_rows"),
                }
            },
        )
        yield
        app_logger.info("shutdown", extra={"event_data": {"event": "shutdown"}})

    app = FastAPI(
        title="Telco Customer Churn Prediction API",
        version="1.0.0",
        description="API prediksi churn dengan structured logging dan metrik Prometheus.",
        lifespan=lifespan,
    )
    app.state.model = model
    app.state.preprocessor = preprocessor
    app.state.drift_monitor = drift_monitor
    app.state.model_name = model_name
    app.state.logger = app_logger

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            duration = time.perf_counter() - started
            app_logger.exception(
                "unhandled_error",
                extra={
                    "event_data": {
                        "event": "unhandled_error",
                        "request_id": request_id,
                        "method": request.method,
                        "path": request.url.path,
                        "duration_ms": round(duration * 1000, 3),
                    }
                },
            )
            raise
        duration = time.perf_counter() - started
        response.headers["X-Request-ID"] = request_id
        app_logger.info(
            "http_request",
            extra={
                "event_data": {
                    "event": "http_request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": round(duration * 1000, 3),
                }
            },
        )
        return response

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_name": model_name,
            "model_loaded": True,
            "drift_window_size": drift_monitor.window.maxlen,
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: CustomerFeatures, request: Request) -> PredictionResponse:
        request_id = request.state.request_id
        started = time.perf_counter()
        try:
            raw = payload.model_dump()
            frame = pd.DataFrame([raw])
            feature_order = getattr(preprocessor, "feature_names_in_", None)
            if feature_order is not None:
                frame = frame[list(feature_order)]
            transformed = preprocessor.transform(frame)
            feature_names = getattr(preprocessor, "get_feature_names_out", None)
            if callable(feature_names):
                transformed = pd.DataFrame(
                    transformed, columns=list(feature_names())
                )
            proba = model.predict_proba(transformed)
            churn_probability = float(np.atleast_2d(proba)[0, 1])
            churn_prediction = int(churn_probability >= 0.5)
            churn_label = "Yes" if churn_prediction == 1 else "No"

            drift_score, drift_detected = drift_monitor.observe(transformed)
        except Exception as exc:
            PREDICTION_ERRORS_TOTAL.inc()
            app_logger.exception(
                "prediction_error",
                extra={
                    "event_data": {
                        "event": "prediction_error",
                        "request_id": request_id,
                        "error": str(exc),
                    }
                },
            )
            raise HTTPException(status_code=500, detail="Gagal menjalankan prediksi") from exc

        latency = time.perf_counter() - started
        PREDICTION_LATENCY_SECONDS.observe(latency)
        PREDICTIONS_TOTAL.labels(predicted_class=churn_label).inc()
        FEATURE_DRIFT_SCORE.set(drift_score)
        FEATURE_DRIFT_DETECTED.set(1.0 if drift_detected else 0.0)

        event_data = {
            "event": "prediction",
            "request_id": request_id,
            "model_name": model_name,
            "churn_prediction": churn_prediction,
            "churn_label": churn_label,
            "churn_probability": round(churn_probability, 4),
            "drift_score": round(drift_score, 4),
            "drift_detected": drift_detected,
            "latency_ms": round(latency * 1000, 3),
        }
        app_logger.info("prediction", extra={"event_data": event_data})
        if drift_detected:
            app_logger.warning(
                "feature_drift_detected",
                extra={
                    "event_data": {
                        "event": "feature_drift_detected",
                        "request_id": request_id,
                        "drift_score": round(drift_score, 4),
                        "threshold": drift_monitor.alert_threshold,
                    }
                },
            )

        return PredictionResponse(
            request_id=request_id,
            churn_prediction=churn_prediction,
            churn_label=churn_label,
            churn_probability=round(churn_probability, 4),
            model_name=model_name,
            drift_score=round(drift_score, 4),
            drift_detected=drift_detected,
        )

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
