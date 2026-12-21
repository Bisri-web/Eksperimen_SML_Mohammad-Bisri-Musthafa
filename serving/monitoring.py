"""Komponen monitoring dan logging untuk layanan prediksi churn.

Berisi:
- JSON structured logging (stdout + file dengan rotasi).
- DriftMonitor: mendeteksi pergeseran distribusi fitur input terhadap data train.
"""
from __future__ import annotations

import json
import logging
import threading
from collections import deque
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import numpy as np


class JsonFormatter(logging.Formatter):
    """Formatter log terstruktur dalam format JSON per baris."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        event_data = getattr(record, "event_data", None)
        if isinstance(event_data, dict):
            payload.update(event_data)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(
    log_dir: str | Path = "logs",
    level: int = logging.INFO,
    logger_name: str = "telco_churn",
) -> logging.Logger:
    """Mengatur logger dengan output JSON ke stdout dan file rotasi."""
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = JsonFormatter()

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        log_path / "app.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


class DriftMonitor:
    """Deteksi drift sederhana berbasis z-score fitur hasil transformasi.

    Nilai drift_score adalah rata-rata proporsi fitur yang |z-score|-nya
    melebihi ambang pada jendela prediksi terakhir. Drift dianggap terdeteksi
    bila drift_score >= drift_alert_threshold.
    """

    def __init__(self, reference_stats: dict[str, Any], window_size: int = 50) -> None:
        self.mean = np.asarray(reference_stats["mean"], dtype=float)
        self.std = np.asarray(reference_stats["std"], dtype=float)
        self.std = np.where(self.std == 0, 1.0, self.std)
        self.feature_names = list(reference_stats.get("feature_names", []))
        self.z_threshold = float(reference_stats.get("z_threshold", 4.0))
        self.alert_threshold = float(reference_stats.get("drift_alert_threshold", 0.2))
        self.window: deque[float] = deque(maxlen=window_size)
        self._lock = threading.Lock()

    def row_drift_score(self, x_transformed: np.ndarray) -> float:
        """Proporsi fitur yang menyimpang > z_threshold untuk satu/lebih baris."""
        arr = np.atleast_2d(np.asarray(x_transformed, dtype=float))
        if arr.shape[1] != self.mean.shape[0]:
            raise ValueError(
                f"Jumlah fitur tidak cocok: {arr.shape[1]} vs {self.mean.shape[0]}"
            )
        z = np.abs((arr - self.mean) / self.std)
        drifted_features = np.mean(z > self.z_threshold, axis=1)
        return float(np.mean(drifted_features))

    def observe(self, x_transformed: np.ndarray) -> tuple[float, bool]:
        """Mencatat observasi baru dan mengembalikan (skor, apakah drift)."""
        score = self.row_drift_score(x_transformed)
        with self._lock:
            self.window.append(score)
            rolling_score = float(np.mean(self.window))
        return rolling_score, rolling_score >= self.alert_threshold
