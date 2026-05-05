from __future__ import annotations

import pandas as pd

from churn.data.audit import (
    audit_churn_data,
    blank_string_summary,
    categorical_value_summary,
    duplicate_summary,
    missing_value_summary,
    numerical_summary,
    skew_summary,
)


def test_missing_value_summary(standardized_churn_df: pd.DataFrame) -> None:
    """Test missing value summary.

    Args:
        standardized_churn_df: Standardized test DataFrame.
    """
    summary = missing_value_summary(standardized_churn_df)

    assert "missing_count" in summary.columns
    assert "missing_percent" in summary.columns
    assert summary.loc["total_charges", "missing_count"] == 0


def test_blank_string_summary_detects_total_charges_blank(
    standardized_churn_df: pd.DataFrame,
) -> None:
    """Test blank string detection.

    Args:
        standardized_churn_df: Standardized test DataFrame.
    """
    summary = blank_string_summary(standardized_churn_df)
    blank_counts = dict(
        zip(summary["column"], summary["blank_string_count"], strict=False)
    )

    assert blank_counts["total_charges"] == 1


def test_duplicate_summary(standardized_churn_df: pd.DataFrame) -> None:
    """Test duplicate summary.

    Args:
        standardized_churn_df: Standardized test DataFrame.
    """
    summary = duplicate_summary(standardized_churn_df, id_column="customer_id")

    assert summary["duplicate_rows"] == 0
    assert summary["duplicate_ids"] == 0


def test_categorical_value_summary(standardized_churn_df: pd.DataFrame) -> None:
    """Test categorical value summary.

    Args:
        standardized_churn_df: Standardized test DataFrame.
    """
    summary = categorical_value_summary(standardized_churn_df)

    assert "gender" in summary
    assert summary["gender"]["n_unique"] == 2
    assert "Female" in summary["gender"]["sample_unique_values"]


def test_numerical_summary(standardized_churn_df: pd.DataFrame) -> None:
    """Test numerical summary.

    Args:
        standardized_churn_df: Standardized test DataFrame.
    """
    summary = numerical_summary(standardized_churn_df)

    assert "tenure" in summary
    assert "monthly_charges" in summary


def test_skew_summary(standardized_churn_df: pd.DataFrame) -> None:
    """Test skew summary.

    Args:
        standardized_churn_df: Standardized test DataFrame.
    """
    summary = skew_summary(standardized_churn_df)

    assert "senior_citizen" in summary
    assert "tenure" in summary


def test_audit_churn_data(
    standardized_churn_df: pd.DataFrame,
    sample_config: dict,
) -> None:
    """Test full churn audit.

    Args:
        standardized_churn_df: Standardized test DataFrame.
        sample_config: Test configuration dictionary.
    """
    summary = audit_churn_data(standardized_churn_df, sample_config)

    assert summary["shape"]["n_rows"] == 4
    assert summary["total_charges_blank_count"] == 1
    assert summary["duplicates"]["duplicate_rows"] == 0
    assert "categorical_values" in summary
