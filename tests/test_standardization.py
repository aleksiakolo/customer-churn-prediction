from __future__ import annotations

import pandas as pd

from churn.data.standardization import standardize_column_names, to_snake_case


def test_to_snake_case_basic_cases() -> None:
    """Test basic snake_case conversion.

    Args:
        None.
    """
    assert to_snake_case("TotalCharges") == "totalcharges"
    assert to_snake_case("Total Charges") == "total_charges"
    assert to_snake_case("payment_method_Credit card (automatic)") == (
        "payment_method_credit_card_automatic"
    )
    assert to_snake_case("InternetService_Fiber optic") == (
        "internetservice_fiber_optic"
    )


def test_standardize_column_names_uses_config_mapping(
    raw_churn_df: pd.DataFrame,
    sample_config: dict,
) -> None:
    """Test that raw dataset columns are renamed using config mapping.

    Args:
        raw_churn_df: Raw test DataFrame.
        sample_config: Test configuration dictionary.
    """
    standardized_df, summary = standardize_column_names(raw_churn_df, sample_config)

    assert "customer_id" in standardized_df.columns
    assert "senior_citizen" in standardized_df.columns
    assert "monthly_charges" in standardized_df.columns
    assert "total_charges" in standardized_df.columns
    assert "churn" in standardized_df.columns
    assert "customerID" not in standardized_df.columns
    assert summary["n_renamed_columns"] == len(raw_churn_df.columns)


def test_standardize_column_names_handles_dummy_columns(sample_config: dict) -> None:
    """Test that dynamically created dummy columns are also cleaned.

    Args:
        sample_config: Test configuration dictionary.
    """
    df = pd.DataFrame(
        {
            "payment_method_Credit card (automatic)": [True, False],
            "internet_service_Fiber optic": [False, True],
        }
    )

    standardized_df, _ = standardize_column_names(df, sample_config)

    assert "payment_method_credit_card_automatic" in standardized_df.columns
    assert "internet_service_fiber_optic" in standardized_df.columns
