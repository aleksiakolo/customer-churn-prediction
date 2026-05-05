from __future__ import annotations

import pandas as pd

from churn.data.cleaning import clean_churn_data
from churn.features.preprocessing import (
    add_scaled_numeric_columns,
    final_preprocessing_checks,
    one_hot_encode_columns,
    preprocess_churn_data,
)


def test_one_hot_encode_columns_creates_clean_dummy_names(
    standardized_churn_df: pd.DataFrame,
    sample_config: dict,
) -> None:
    """Test one-hot encoding and standardized dummy column names.

    Args:
        standardized_churn_df: Standardized test DataFrame.
        sample_config: Test configuration dictionary.
    """
    cleaned_df, _ = clean_churn_data(standardized_churn_df, sample_config)

    encoded_df, encoded_columns = one_hot_encode_columns(
        df=cleaned_df,
        categorical_columns=sample_config["columns"]["categorical_columns"],
        cfg=sample_config,
        drop_first=True,
    )

    assert "gender_male" in encoded_df.columns
    assert "internet_service_fiber_optic" in encoded_df.columns
    assert "payment_method_credit_card_automatic" in encoded_df.columns
    assert "payment_method_Credit card (automatic)" not in encoded_df.columns
    assert "gender_Male" not in encoded_df.columns
    assert "gender_male" in encoded_columns


def test_add_scaled_numeric_columns(
    standardized_churn_df: pd.DataFrame,
    sample_config: dict,
) -> None:
    """Test scaled numeric columns are added.

    Args:
        standardized_churn_df: Standardized test DataFrame.
        sample_config: Test configuration dictionary.
    """
    cleaned_df, _ = clean_churn_data(standardized_churn_df, sample_config)

    scaled_df, scaled_columns = add_scaled_numeric_columns(
        df=cleaned_df,
        numeric_columns=sample_config["columns"]["numeric_columns"],
    )

    assert "tenure_scaled" in scaled_df.columns
    assert "monthly_charges_scaled" in scaled_df.columns
    assert "total_charges_scaled" in scaled_df.columns
    assert set(scaled_columns) == {
        "tenure_scaled",
        "monthly_charges_scaled",
        "total_charges_scaled",
    }


def test_final_preprocessing_checks(
    standardized_churn_df: pd.DataFrame,
    sample_config: dict,
) -> None:
    """Test final preprocessing checks.

    Args:
        standardized_churn_df: Standardized test DataFrame.
        sample_config: Test configuration dictionary.
    """
    cleaned_df, _ = clean_churn_data(standardized_churn_df, sample_config)
    checks = final_preprocessing_checks(cleaned_df)

    assert checks["n_rows"] == 4
    assert checks["total_missing_values"] == 0
    assert "dtypes" in checks


def test_preprocess_churn_data_full(
    standardized_churn_df: pd.DataFrame,
    sample_config: dict,
) -> None:
    """Test full preprocessing after cleaning.

    Args:
        standardized_churn_df: Standardized test DataFrame.
        sample_config: Test configuration dictionary.
    """
    cleaned_df, _ = clean_churn_data(standardized_churn_df, sample_config)
    processed_df, summary = preprocess_churn_data(cleaned_df, sample_config)

    assert processed_df.shape[0] == 4
    assert "gender_male" in processed_df.columns
    assert "payment_method_credit_card_automatic" in processed_df.columns
    assert "tenure_scaled" in processed_df.columns
    assert summary["final_checks"]["total_missing_values"] == 0
