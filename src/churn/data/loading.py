from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from churn.config import Config, get_target_column, resolve_path

DATA_INTERPRETATIONS = {
    "customer_id": "Unique customer identifier",
    "gender": "Customer gender",
    "senior_citizen": "Whether the customer is a senior citizen",
    "partner": "Whether the customer has a partner",
    "dependents": "Whether the customer has dependents",
    "tenure": "Customer tenure in months",
    "phone_service": "Whether the customer has phone service",
    "multiple_lines": "Whether the customer has multiple phone lines",
    "internet_service": "Type of internet service",
    "online_security": "Whether the customer has online security",
    "online_backup": "Whether the customer has online backup",
    "device_protection": "Whether the customer has device protection",
    "tech_support": "Whether the customer has tech support",
    "streaming_tv": "Whether the customer has streaming TV",
    "streaming_movies": "Whether the customer has streaming movies",
    "contract": "Type of customer contract",
    "paperless_billing": "Whether the customer uses paperless billing",
    "payment_method": "Payment method used by the customer",
    "monthly_charges": "Monthly amount charged",
    "total_charges": "Total amount charged",
    "churn": "Whether the customer churned",
}

VARIABLE_TYPES = {
    "customer_id": "identifier",
    "gender": "categorical_binary",
    "senior_citizen": "binary_numeric",
    "partner": "categorical_binary",
    "dependents": "categorical_binary",
    "tenure": "numerical",
    "phone_service": "categorical_binary",
    "multiple_lines": "categorical_multi",
    "internet_service": "categorical_multi",
    "online_security": "categorical_multi",
    "online_backup": "categorical_multi",
    "device_protection": "categorical_multi",
    "tech_support": "categorical_multi",
    "streaming_tv": "categorical_multi",
    "streaming_movies": "categorical_multi",
    "contract": "categorical_multi",
    "paperless_billing": "categorical_binary",
    "payment_method": "categorical_multi",
    "monthly_charges": "numerical",
    "total_charges": "needs_type_fix",
    "churn": "target_binary",
}


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV file into a DataFrame.

    Args:
        path: Path to the CSV file.

    Returns:
        Loaded DataFrame.
    """
    return pd.read_csv(path)


def load_churn_data(config: Config) -> pd.DataFrame:
    """Load the raw customer churn dataset from config.

    Args:
        config: Project configuration dictionary.

    Returns:
        Raw churn DataFrame.
    """
    raw_path = resolve_path(config, config["data"]["raw_path"])

    return load_csv(raw_path)


def summarize_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Create a basic structural summary of a DataFrame.

    Args:
        df: Input DataFrame.

    Returns:
        Dictionary with shape, columns, and dtypes.
    """
    dtypes = {}

    for column, dtype in df.dtypes.items():
        dtypes[column] = str(dtype)

    return {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "columns": df.columns.tolist(),
        "dtypes": dtypes,
    }


def get_feature_groups(config: Config) -> dict[str, list[str]]:
    """Read feature groups from config.

    Args:
        config: Project configuration dictionary.

    Returns:
        Dictionary mapping feature group names to column lists.
    """
    feature_groups = config.get("feature_groups", {})

    return {group: list(columns) for group, columns in feature_groups.items()}


def build_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """Build a simple data dictionary for the dataset.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with feature names and draft interpretations.
    """
    rows = []

    for column in df.columns:
        rows.append(
            {
                "feature": column,
                "draft_interpretation": DATA_INTERPRETATIONS.get(
                    column,
                    "Needs documentation",
                ),
            }
        )

    return pd.DataFrame(rows)


def build_variable_type_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build a simple variable type assessment table.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with feature names and likely variable types.
    """
    rows = []

    for column in df.columns:
        rows.append(
            {
                "feature": column,
                "likely_type": VARIABLE_TYPES.get(column, "unknown"),
            }
        )

    return pd.DataFrame(rows)


def get_churn_distribution(
    df: pd.DataFrame,
    target_column: str,
) -> pd.DataFrame:
    """Calculate target class counts and percentages.

    Args:
        df: Input DataFrame.
        target_column: Name of the target column.

    Returns:
        DataFrame with count and percentage per target class.
    """
    counts = df[target_column].value_counts(dropna=False)
    percentages = df[target_column].value_counts(normalize=True, dropna=False)
    percentages = percentages.mul(100).round(2)

    distribution = pd.DataFrame(
        {
            "count": counts,
            "percent": percentages,
        }
    )

    distribution.index.name = target_column

    return distribution.reset_index()


def build_initial_intake_summary(
    df: pd.DataFrame,
    config: Config,
) -> dict[str, Any]:
    """Build the initial dataset intake summary from Notebook 01 logic.

    Args:
        df: Input DataFrame.
        config: Project configuration dictionary.

    Returns:
        Dictionary containing structural and target summaries.
    """
    target_column = get_target_column(config)

    return {
        "structure": summarize_dataframe(df),
        "feature_groups": get_feature_groups(config),
        "target_distribution": get_churn_distribution(
            df,
            target_column,
        ).to_dict(orient="records"),
    }
