"""
Automated preprocessing for Telco Customer Churn.
The transformations are fitted on the training split only to reduce data leakage.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(input_path: str | Path) -> pd.DataFrame:
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {path}")
    return pd.read_csv(path)


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    if "Churn" not in df.columns:
        raise ValueError("Dataset harus memiliki kolom target 'Churn'.")
    data = df.copy().drop_duplicates().reset_index(drop=True)

    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

    data["Churn"] = data["Churn"].astype("string").str.strip()
    data = data.dropna(subset=["Churn"])
    data = data[data["Churn"].isin(["Yes", "No"])].copy()

    if data.empty:
        raise ValueError("Dataset kosong setelah validasi target.")
    if data["Churn"].nunique() != 2:
        raise ValueError("Target Churn harus memiliki dua kelas: Yes dan No.")
    return data


def preprocess_data(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
):
    feature_drop = [c for c in ["Churn", "customerID"] if c in df.columns]
    X = df.drop(columns=feature_drop)
    y = df["Churn"].map({"No": 0, "Yes": 1}).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    numeric_features = X_train.select_dtypes(include="number").columns.tolist()
    categorical_features = X_train.select_dtypes(exclude="number").columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
    ])

    X_train_array = preprocessor.fit_transform(X_train)
    X_test_array = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    X_train_out = pd.DataFrame(X_train_array, columns=feature_names)
    X_test_out = pd.DataFrame(X_test_array, columns=feature_names)
    y_train_out = y_train.reset_index(drop=True).to_frame("Churn")
    y_test_out = y_test.reset_index(drop=True).to_frame("Churn")

    return X_train_out, X_test_out, y_train_out, y_test_out, preprocessor


def save_data(results, output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test, preprocessor = results

    X_train.to_csv(output / "X_train.csv", index=False)
    X_test.to_csv(output / "X_test.csv", index=False)
    y_train.to_csv(output / "y_train.csv", index=False)
    y_test.to_csv(output / "y_test.csv", index=False)
    joblib.dump(preprocessor, output / "preprocessor.joblib")


def run_preprocessing(input_path: str | Path, output_dir: str | Path):
    raw = load_data(input_path)
    validated = validate_data(raw)
    results = preprocess_data(validated)
    save_data(results, output_dir)
    print(f"Raw data shape: {raw.shape}")
    print(f"Validated data shape: {validated.shape}")
    print(f"Training rows: {len(results[0])}")
    print(f"Testing rows: {len(results[1])}")
    print(f"Processed features: {results[0].shape[1]}")
    print(f"Output saved to: {Path(output_dir).resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocessing Telco Customer Churn")
    parser.add_argument(
        "--input",
        default="Telco-Customer-Churn/WA_Fn-UseC_-Telco-Customer-Churn.csv",
        help="Path dataset CSV mentah",
    )
    parser.add_argument(
        "--output",
        default="preprocessing/Telco-Customer-Churn_preprocessing",
        help="Folder output preprocessing",
    )
    args = parser.parse_args()
    run_preprocessing(args.input, args.output)
