from __future__ import annotations

from typing import Any

import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

from churn.config import Config, get_id_column


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate missing value counts and percentages.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with missing counts and percentages by column.
    """
    missing_counts = df.isna().sum().sort_values(ascending=False)
    missing_percent = missing_counts.div(len(df)).mul(100)

    return pd.DataFrame(
        {
            "missing_count": missing_counts,
            "missing_percent": missing_percent,
        }
    )


def blank_string_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Count blank strings in text-like columns.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with blank string counts by column.
    """
    rows = []

    for column in df.columns:
        series = df[column]

        if is_object_dtype(series) or is_string_dtype(series):
            blank_count = int(series.astype(str).str.strip().eq("").sum())

            rows.append(
                {
                    "column": column,
                    "blank_string_count": blank_count,
                }
            )

    return pd.DataFrame(rows).sort_values(
        by="blank_string_count",
        ascending=False,
    )


def duplicate_summary(
    df: pd.DataFrame,
    id_column: str | None = None,
) -> dict[str, int | None]:
    """Summarize duplicate rows and duplicate customer identifiers.

    Args:
        df: Input DataFrame.
        id_column: Optional identifier column to check for duplicates.

    Returns:
        Dictionary with duplicate counts.
    """
    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = None

    if id_column is not None and id_column in df.columns:
        duplicate_ids = int(df[id_column].duplicated().sum())

    return {
        "duplicate_rows": duplicate_rows,
        "duplicate_ids": duplicate_ids,
    }


def categorical_value_summary(
    df: pd.DataFrame,
    max_values: int = 30,
) -> dict[str, Any]:
    """Collect unique values for categorical columns.

    Args:
        df: Input DataFrame.
        max_values: Maximum number of values to store per column.

    Returns:
        Dictionary with categorical value summaries.
    """
    categorical_columns = df.select_dtypes(include=["object", "string"]).columns
    summary = {}

    for column in categorical_columns:
        value_counts = df[column].value_counts(dropna=False)
        unique_values = df[column].dropna().unique().tolist()

        summary[column] = {
            "n_unique": int(df[column].nunique(dropna=False)),
            "sample_unique_values": unique_values[:max_values],
            "top_value_counts": value_counts.head(max_values).to_dict(),
        }

    return summary


def numerical_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize numerical columns.

    Args:
        df: Input DataFrame.

    Returns:
        Dictionary containing numerical descriptive statistics.
    """
    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()

    if not numeric_columns:
        return {}

    return df[numeric_columns].describe().to_dict()


def skew_summary(df: pd.DataFrame) -> dict[str, float]:
    """Calculate skewness for numerical columns.

    Args:
        df: Input DataFrame.

    Returns:
        Dictionary mapping numerical columns to skewness values.
    """
    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
    output = {}

    for column in numeric_columns:
        output[column] = float(df[column].skew())

    return output


def audit_churn_data(df: pd.DataFrame, config: Config) -> dict[str, Any]:
    """Run a data quality audit for the churn dataset.

    Args:
        df: Raw churn DataFrame.
        config: Project configuration dictionary.

    Returns:
        Dictionary containing audit outputs.
    """
    id_column = get_id_column(config)
    columns_config = config.get("columns", {})
    total_charges_column = columns_config.get(
        "total_charges_column",
        "TotalCharges",
    )

    blank_summary = blank_string_summary(df)
    total_charges_blank_count = 0

    if total_charges_column in df.columns:
        total_charges_blank_count = int(
            df[total_charges_column].astype(str).str.strip().eq("").sum()
        )

    return {
        "shape": {
            "n_rows": int(df.shape[0]),
            "n_columns": int(df.shape[1]),
        },
        "missing_values": missing_value_summary(df).to_dict(orient="index"),
        "blank_strings": blank_summary.to_dict(orient="records"),
        "total_charges_blank_count": total_charges_blank_count,
        "duplicates": duplicate_summary(df, id_column=id_column),
        "categorical_values": categorical_value_summary(df),
        "numerical_summary": numerical_summary(df),
        "skew": skew_summary(df),
    }
