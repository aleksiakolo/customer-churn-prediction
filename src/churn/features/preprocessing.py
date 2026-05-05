from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.preprocessing import StandardScaler

from churn.config import Config, get_column_list
from churn.data.standardization import standardize_column_names


def one_hot_encode_columns(
    df: pd.DataFrame,
    categorical_columns: list[str],
    cfg: Config,
    drop_first: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """One-hot encode selected categorical columns.

    Args:
        df: Input DataFrame.
        categorical_columns: Categorical columns to encode.
        cfg: Project configuration dictionary.
        drop_first: Whether to drop the first category from each encoded column.

    Returns:
        Tuple of encoded DataFrame and newly created column names.
    """
    existing_columns = []

    for column in categorical_columns:
        if column in df.columns:
            existing_columns.append(column)

    before_columns = set(df.columns)

    encoded = pd.get_dummies(
        df,
        columns=existing_columns,
        drop_first=drop_first,
    )

    encoded, _ = standardize_column_names(encoded, cfg)

    created_columns = []

    for column in encoded.columns:
        if column not in before_columns:
            created_columns.append(column)

    return encoded, created_columns


def add_scaled_numeric_columns(
    df: pd.DataFrame,
    numeric_columns: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Add standardized versions of selected numeric columns.

    Args:
        df: Input DataFrame.
        numeric_columns: Numeric columns to scale.

    Returns:
        Tuple of transformed DataFrame and created scaled column names.
    """
    transformed = df.copy()
    created_columns = []

    for column in numeric_columns:
        if column not in transformed.columns:
            continue

        scaler = StandardScaler()
        scaled_values = scaler.fit_transform(transformed[[column]])

        scaled_column = f"{column}_scaled"
        transformed[scaled_column] = scaled_values[:, 0]
        created_columns.append(scaled_column)

    return transformed, created_columns


def final_preprocessing_checks(df: pd.DataFrame) -> dict[str, Any]:
    """Create final checks after preprocessing.

    Args:
        df: Preprocessed DataFrame.

    Returns:
        Dictionary with final preprocessing checks.
    """
    dtypes = {}

    for column, dtype in df.dtypes.items():
        dtypes[column] = str(dtype)

    return {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "total_missing_values": int(df.isna().sum().sum()),
        "dtypes": dtypes,
    }


def preprocess_churn_data(
    df: pd.DataFrame,
    config: Config,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Encode and scale the cleaned churn dataset.

    Args:
        df: Cleaned churn DataFrame.
        config: Project configuration dictionary.

    Returns:
        Tuple of preprocessed DataFrame and preprocessing summary.
    """
    preprocessing_config = config.get("preprocessing", {})

    drop_first = bool(preprocessing_config.get("drop_first", True))
    add_scaled_columns = bool(preprocessing_config.get("add_scaled_columns", True))

    processed, encoded_columns = one_hot_encode_columns(
        df=df,
        categorical_columns=get_column_list(config, "categorical_columns"),
        cfg=config,
        drop_first=drop_first,
    )

    scaled_columns = []

    if add_scaled_columns:
        processed, scaled_columns = add_scaled_numeric_columns(
            df=processed,
            numeric_columns=get_column_list(config, "numeric_columns"),
        )

    summary = {
        "input_shape": {
            "n_rows": int(df.shape[0]),
            "n_columns": int(df.shape[1]),
        },
        "output_shape": {
            "n_rows": int(processed.shape[0]),
            "n_columns": int(processed.shape[1]),
        },
        "encoded_columns": encoded_columns,
        "scaled_columns": scaled_columns,
        "final_checks": final_preprocessing_checks(processed),
    }

    return processed, summary
