from __future__ import annotations

import pandas as pd

from churn.data.cleaning import (
    clean_churn_data,
    clean_total_charges,
    convert_binary_columns,
    drop_identifier_columns,
    encode_contract_column,
    standardize_no_service_values,
)


def test_clean_total_charges_imputes_blank_values(
    standardized_churn_df: pd.DataFrame,
) -> None:
    """Test total charges conversion and imputation.

    Args:
        standardized_churn_df: Standardized test DataFrame.
    """
    cleaned_df, summary = clean_total_charges(
        df=standardized_churn_df,
        total_charges_column="total_charges",
        tenure_column="tenure",
        monthly_charges_column="monthly_charges",
    )

    assert cleaned_df["total_charges"].isna().sum() == 0
    assert pd.api.types.is_numeric_dtype(cleaned_df["total_charges"])
    assert summary["blank_strings_before"] == 1
    assert summary["missing_after_conversion"] == 1


def test_convert_binary_columns(
    standardized_churn_df: pd.DataFrame,
    sample_config: dict,
) -> None:
    """Test binary Yes/No conversion.

    Args:
        standardized_churn_df: Standardized test DataFrame.
        sample_config: Test configuration dictionary.
    """
    binary_columns = sample_config["columns"]["binary_columns"]
    mapping = sample_config["mappings"]["binary"]

    converted_df, converted_columns = convert_binary_columns(
        df=standardized_churn_df,
        binary_columns=binary_columns,
        mapping=mapping,
    )

    assert "partner" in converted_columns
    assert "churn" in converted_columns
    assert set(converted_df["churn"].unique().tolist()) == {0, 1}


def test_standardize_no_service_values(
    standardized_churn_df: pd.DataFrame,
    sample_config: dict,
) -> None:
    """Test replacement of no-service category values.

    Args:
        standardized_churn_df: Standardized test DataFrame.
        sample_config: Test configuration dictionary.
    """
    columns = sample_config["columns"]["no_service_columns"]
    replacements = sample_config["mappings"]["no_service_replacements"]

    cleaned_df, changed_columns = standardize_no_service_values(
        df=standardized_churn_df,
        columns=columns,
        replacements=replacements,
    )

    assert "multiple_lines" in changed_columns
    assert "No phone service" not in cleaned_df["multiple_lines"].unique()
    assert "No internet service" not in cleaned_df["online_security"].unique()


def test_encode_contract_column(
    standardized_churn_df: pd.DataFrame,
    sample_config: dict,
) -> None:
    """Test contract ordinal encoding.

    Args:
        standardized_churn_df: Standardized test DataFrame.
        sample_config: Test configuration dictionary.
    """
    encoded_df, was_encoded = encode_contract_column(
        df=standardized_churn_df,
        contract_column="contract",
        mapping=sample_config["mappings"]["contract"],
    )

    assert was_encoded is True
    assert set(encoded_df["contract"].unique().tolist()) == {0, 1, 2}


def test_drop_identifier_columns(standardized_churn_df: pd.DataFrame) -> None:
    """Test dropping identifier columns.

    Args:
        standardized_churn_df: Standardized test DataFrame.
    """
    cleaned_df, dropped_columns = drop_identifier_columns(
        df=standardized_churn_df,
        identifier_columns=["customer_id"],
    )

    assert "customer_id" in dropped_columns
    assert "customer_id" not in cleaned_df.columns


def test_clean_churn_data_full(
    standardized_churn_df: pd.DataFrame,
    sample_config: dict,
) -> None:
    """Test full cleaning pipeline.

    Args:
        standardized_churn_df: Standardized test DataFrame.
        sample_config: Test configuration dictionary.
    """
    cleaned_df, summary = clean_churn_data(standardized_churn_df, sample_config)

    assert "customer_id" not in cleaned_df.columns
    assert cleaned_df["total_charges"].isna().sum() == 0
    assert set(cleaned_df["churn"].unique().tolist()) == {0, 1}
    assert set(cleaned_df["contract"].unique().tolist()) == {0, 1, 2}
    assert summary["remaining_missing_values"] == 0
