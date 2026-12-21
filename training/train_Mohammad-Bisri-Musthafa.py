"""CLI training model Telco Customer Churn.

Contoh:
    python training/train_Mohammad-Bisri-Musthafa.py
    python training/train_Mohammad-Bisri-Musthafa.py --skip-mlflow
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (  # noqa: E402
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_TEST_DIR,
    run_training,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Training model Telco Customer Churn")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_TEST_DIR),
        help="Folder hasil preprocessing (X_train/X_test/y_train/y_test/preprocessor)",
    )
    parser.add_argument(
        "--artifacts",
        default=str(DEFAULT_ARTIFACTS_DIR),
        help="Folder output artefak model",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
        help="URI tracking MLflow (default: sqlite:///mlflow.db atau env MLFLOW_TRACKING_URI)",
    )
    parser.add_argument(
        "--skip-mlflow",
        action="store_true",
        help="Lewati pencatatan eksperimen ke MLflow",
    )
    args = parser.parse_args()

    run_training(
        test_dir=args.input,
        artifacts_dir=args.artifacts,
        tracking_uri=args.tracking_uri,
        use_mlflow=not args.skip_mlflow,
    )


if __name__ == "__main__":
    main()
