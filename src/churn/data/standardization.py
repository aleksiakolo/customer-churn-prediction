from __future__ import annotations

import re
from typing import Any

import pandas as pd

from churn.config import Config


def to_snake_case(value: str) -> str:
    """Convert a string to snake_case.

    Args:
        value: Input string.

    Returns:
        Snake_case version of the input string.
    """
    value = value.strip()
    value = re.sub(r"[^0-9a-zA-Z]+", "_", value)
    value = re.sub(r"_+", "_", value)
    value = value.strip("_")

    return value.lower()


def standardize_column_names(
    df: pd.DataFrame,
    config: Config,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rename raw dataset columns and normalize all column names to snake_case.

    Args:
        df: Input DataFrame.
        config: Project configuration dictionary.

    Returns:
        Tuple of standardized DataFrame and standardization summary.
    """
    standardized = df.copy()

    standardization_config = config.get("standardization", {})
    column_renames = standardization_config.get("column_renames", {})

    rename_map = {}

    for column in standardized.columns:
        if column in column_renames:
            rename_map[column] = column_renames[column]
        else:
            rename_map[column] = to_snake_case(str(column))

    standardized = standardized.rename(columns=rename_map)

    summary = {
        "input_columns": df.columns.tolist(),
        "output_columns": standardized.columns.tolist(),
        "renamed_columns": rename_map,
        "n_renamed_columns": len(rename_map),
    }

    return standardized, summary
