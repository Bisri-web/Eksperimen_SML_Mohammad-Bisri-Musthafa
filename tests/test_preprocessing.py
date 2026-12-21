"""Test untuk tahap eksperimen/preprocessing dataset."""
from __future__ import annotations

import pandas as pd
import pytest


def test_validate_data_cleans_and_requires_two_classes(automate_module, sample_raw_df):
    df = sample_raw_df.copy()
    duplicated = df.iloc[[0]].copy()
    dirty = pd.concat([df, duplicated], ignore_index=True)

    cleaned = automate_module.validate_data(dirty)

    assert len(cleaned) == len(df)
    assert cleaned["Churn"].isin(["Yes", "No"]).all()
    assert set(cleaned["Churn"]) == {"Yes", "No"}
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert cleaned["TotalCharges"].isna().sum() >= 2


def test_validate_data_rejects_missing_target(automate_module, sample_raw_df):
    with pytest.raises(ValueError, match="Churn"):
        automate_module.validate_data(sample_raw_df.drop(columns=["Churn"]))


def test_preprocess_data_split_is_stratified_and_fits_on_train(automate_module, sample_raw_df):
    cleaned = automate_module.validate_data(sample_raw_df)

    X_train, X_test, y_train, y_test, preprocessor = automate_module.preprocess_data(
        cleaned, test_size=0.2, random_state=42
    )

    assert len(X_train) == 128
    assert len(X_test) == 32
    assert X_train.shape[1] == X_test.shape[1]
    assert "Churn" not in X_train.columns
    assert "customerID" not in X_train.columns
    assert set(y_train["Churn"].unique()) == {0, 1}
    assert set(y_test["Churn"].unique()) == {0, 1}
    assert not X_train.isna().any().any()
    assert not X_test.isna().any().any()

    # Proporsi target train dan test harus sama (stratified split).
    assert abs(y_train["Churn"].mean() - y_test["Churn"].mean()) < 0.06

    # Preprocessor hanya di-fit pada data training: jumlah fitur output konsisten.
    assert X_train.shape[1] == len(preprocessor.get_feature_names_out())


def test_run_preprocessing_writes_outputs(automate_module, sample_raw_df, tmp_path):
    raw_path = tmp_path / "raw.csv"
    out_dir = tmp_path / "processed"
    sample_raw_df.to_csv(raw_path, index=False)

    automate_module.run_preprocessing(raw_path, out_dir)

    for name in ("X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"):
        assert (out_dir / name).is_file()
        assert (out_dir / name).stat().st_size > 0
    assert (out_dir / "preprocessor.joblib").is_file()
