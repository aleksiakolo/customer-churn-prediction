from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from churn.config import Config, get_column_list


def clean_total_charges(
    df: pd.DataFrame,
    total_charges_column: str,
    tenure_column: str,
    monthly_charges_column: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convert TotalCharges to numeric and impute missing values.

    Args:
        df: Input DataFrame.
        total_charges_column: Name of the total charges column.
        tenure_column: Name of the tenure column.
        monthly_charges_column: Name of the monthly charges column.

    Returns:
        Tuple of cleaned DataFrame and cleaning summary.
    """
    cleaned = df.copy()

    blank_count = int(
        cleaned[total_charges_column].astype(str).str.strip().eq("").sum()
    )

    cleaned[total_charges_column] = cleaned[total_charges_column].replace(
        r"^\s*$",
        np.nan,
        regex=True,
    )
    cleaned[total_charges_column] = pd.to_numeric(
        cleaned[total_charges_column],
        errors="coerce",
    )

    missing_after_conversion = int(cleaned[total_charges_column].isna().sum())

    domain_imputation = cleaned[tenure_column] * cleaned[monthly_charges_column]
    cleaned[total_charges_column] = cleaned[total_charges_column].fillna(
        domain_imputation
    )

    missing_after_domain_rule = int(cleaned[total_charges_column].isna().sum())

    median_value = float(cleaned[total_charges_column].median())
    cleaned[total_charges_column] = cleaned[total_charges_column].fillna(median_value)

    missing_after_median = int(cleaned[total_charges_column].isna().sum())

    summary = {
        "column": total_charges_column,
        "blank_strings_before": blank_count,
        "missing_after_conversion": missing_after_conversion,
        "missing_after_domain_rule": missing_after_domain_rule,
        "median_fallback_value": median_value,
        "missing_after_median": missing_after_median,
    }

    return cleaned, summary


def convert_binary_columns(
    df: pd.DataFrame,
    binary_columns: list[str],
    mapping: dict[str, int],
) -> tuple[pd.DataFrame, list[str]]:
    """Convert Yes/No columns into numeric binary columns.

    Args:
        df: Input DataFrame.
        binary_columns: Columns to convert.
        mapping: Mapping from string labels to numeric values.

    Returns:
        Tuple of transformed DataFrame and converted column names.
    """
    cleaned = df.copy()
    converted_columns = []

    for column in binary_columns:
        if column not in cleaned.columns:
            continue

        unique_values = set(cleaned[column].dropna().unique().tolist())

        if unique_values.issubset(set(mapping.keys())):
            cleaned[column] = cleaned[column].map(mapping).astype(int)
            converted_columns.append(column)

    return cleaned, converted_columns


def standardize_no_service_values(
    df: pd.DataFrame,
    columns: list[str],
    replacements: dict[str, str],
) -> tuple[pd.DataFrame, list[str]]:
    """Replace service-specific missing categories with standard values.

    Args:
        df: Input DataFrame.
        columns: Columns where service-specific values should be replaced.
        replacements: Replacement mapping.

    Returns:
        Tuple of transformed DataFrame and changed column names.
    """
    cleaned = df.copy()
    changed_columns = []

    for column in columns:
        if column not in cleaned.columns:
            continue

        cleaned[column] = cleaned[column].replace(replacements)
        changed_columns.append(column)

    return cleaned, changed_columns


def encode_contract_column(
    df: pd.DataFrame,
    contract_column: str,
    mapping: dict[str, int],
) -> tuple[pd.DataFrame, bool]:
    """Encode the contract column as an ordinal numeric feature.

    Args:
        df: Input DataFrame.
        contract_column: Name of the contract column.
        mapping: Mapping from contract label to integer value.

    Returns:
        Tuple of transformed DataFrame and whether encoding was applied.
    """
    cleaned = df.copy()

    if contract_column not in cleaned.columns:
        return cleaned, False

    cleaned[contract_column] = cleaned[contract_column].map(mapping)

    if cleaned[contract_column].notna().all():
        cleaned[contract_column] = cleaned[contract_column].astype(int)

    return cleaned, True


def drop_identifier_columns(
    df: pd.DataFrame,
    identifier_columns: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Drop identifier columns that should not be used for modeling.

    Args:
        df: Input DataFrame.
        identifier_columns: Identifier columns to drop.

    Returns:
        Tuple of transformed DataFrame and dropped column names.
    """
    cleaned = df.copy()
    existing_columns = []

    for column in identifier_columns:
        if column in cleaned.columns:
            existing_columns.append(column)

    cleaned = cleaned.drop(columns=existing_columns)

    return cleaned, existing_columns


def clean_churn_data(
    df: pd.DataFrame,
    config: Config,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run all cleaning steps from the first preprocessing notebook.

    Args:
        df: Raw churn DataFrame with standardized column names.
        config: Project configuration dictionary.

    Returns:
        Tuple of cleaned DataFrame and cleaning summary.
    """
    columns_config = config.get("columns", {})
    mappings = config.get("mappings", {})

    total_charges_column = columns_config.get(
        "total_charges_column",
        "total_charges",
    )
    tenure_column = columns_config.get("tenure_column", "tenure")
    monthly_charges_column = columns_config.get(
        "monthly_charges_column",
        "monthly_charges",
    )
    contract_column = columns_config.get("contract_column", "contract")

    cleaned, total_charges_summary = clean_total_charges(
        df=df,
        total_charges_column=total_charges_column,
        tenure_column=tenure_column,
        monthly_charges_column=monthly_charges_column,
    )

    cleaned, converted_binary_columns = convert_binary_columns(
        df=cleaned,
        binary_columns=get_column_list(config, "binary_columns"),
        mapping=mappings.get("binary", {"Yes": 1, "No": 0}),
    )

    cleaned, standardized_service_columns = standardize_no_service_values(
        df=cleaned,
        columns=get_column_list(config, "no_service_columns"),
        replacements=mappings.get(
            "no_service_replacements",
            {
                "No internet service": "No",
                "No phone service": "No",
            },
        ),
    )

    cleaned, contract_encoded = encode_contract_column(
        df=cleaned,
        contract_column=contract_column,
        mapping=mappings.get(
            "contract",
            {
                "Month-to-month": 0,
                "One year": 1,
                "Two year": 2,
            },
        ),
    )

    cleaned, dropped_identifier_columns = drop_identifier_columns(
        df=cleaned,
        identifier_columns=get_column_list(config, "identifier_columns"),
    )

    summary = {
        "input_shape": {
            "n_rows": int(df.shape[0]),
            "n_columns": int(df.shape[1]),
        },
        "output_shape": {
            "n_rows": int(cleaned.shape[0]),
            "n_columns": int(cleaned.shape[1]),
        },
        "total_charges": total_charges_summary,
        "converted_binary_columns": converted_binary_columns,
        "standardized_service_columns": standardized_service_columns,
        "contract_encoded": contract_encoded,
        "dropped_identifier_columns": dropped_identifier_columns,
        "remaining_missing_values": int(cleaned.isna().sum().sum()),
    }

    return cleaned, summary
