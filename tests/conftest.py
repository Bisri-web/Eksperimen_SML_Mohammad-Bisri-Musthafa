"""Fixture bersama untuk test suite."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def automate_module():
    return load_module(
        "automate_preprocessing",
        REPO_ROOT / "preprocessing" / "automate_Mohammad-Bisri-Musthafa.py",
    )


@pytest.fixture(scope="session")
def pipeline_module():
    return load_module(
        "training_pipeline",
        REPO_ROOT / "training" / "pipeline.py",
    )


@pytest.fixture(scope="session")
def sample_raw_df() -> pd.DataFrame:
    """Data mentah sintetis kecil dengan skema yang sama seperti Telco Churn."""
    rows = []
    contracts = ["Month-to-month", "One year", "Two year"]
    internets = ["DSL", "Fiber optic", "No"]
    payments = [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    for i in range(160):
        churn = "Yes" if (i % 4 == 0) else "No"
        rows.append(
            {
                "customerID": f"CUST-{i:04d}",
                "gender": "Female" if i % 2 == 0 else "Male",
                "SeniorCitizen": i % 2,
                "Partner": "Yes" if i % 3 == 0 else "No",
                "Dependents": "No" if i % 5 else "Yes",
                "tenure": (i % 60) + 1,
                "PhoneService": "Yes" if i % 7 else "No",
                "MultipleLines": ["No", "Yes", "No phone service"][i % 3],
                "InternetService": internets[i % 3],
                "OnlineSecurity": ["No", "Yes", "No internet service"][i % 3],
                "OnlineBackup": ["Yes", "No", "No internet service"][i % 3],
                "DeviceProtection": ["No", "Yes", "No internet service"][i % 3],
                "TechSupport": ["Yes", "No", "No internet service"][i % 3],
                "StreamingTV": ["No", "Yes", "No internet service"][i % 3],
                "StreamingMovies": ["Yes", "No", "No internet service"][i % 3],
                "Contract": contracts[i % 3],
                "PaperlessBilling": "Yes" if i % 2 == 0 else "No",
                "PaymentMethod": payments[i % 4],
                "MonthlyCharges": 20.0 + (i % 80),
                "TotalCharges": " " if i in (0, 1) else str((20.0 + (i % 80)) * ((i % 60) + 1)),
                "Churn": churn,
            }
        )
    return pd.DataFrame(rows)
