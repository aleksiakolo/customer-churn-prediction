from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from churn.config import load_config, resolve_path
from churn.data.audit import audit_churn_data
from churn.data.cleaning import clean_churn_data
from churn.data.loading import build_initial_intake_summary, load_churn_data
from churn.data.standardization import standardize_column_names
from churn.features.preprocessing import preprocess_churn_data
from churn.utils import ensure_directory, save_json


def run_data_audit(
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Run the raw data standardization and audit checks.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing the audit summary.
    """
    config = load_config(config_path)

    raw_df = load_churn_data(config)
    df, standardization_summary = standardize_column_names(raw_df, config)

    intake_summary = build_initial_intake_summary(df, config)
    audit_summary = audit_churn_data(df, config)

    summary = {
        "standardization": standardization_summary,
        "intake": intake_summary,
        "audit": audit_summary,
    }

    output_path = resolve_path(config, config["data"]["audit_summary_path"])
    save_json(summary, output_path)

    return summary


def run_preprocessing_pipeline(
    config_path: str | Path = "configs/default.yaml",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run loading, standardization, cleaning, preprocessing, and saving.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Tuple of processed DataFrame and pipeline summary.
    """
    config = load_config(config_path)

    raw_df = load_churn_data(config)
    df, standardization_summary = standardize_column_names(raw_df, config)

    audit_summary = audit_churn_data(df, config)

    cleaned_df, cleaning_summary = clean_churn_data(df, config)
    processed_df, preprocessing_summary = preprocess_churn_data(cleaned_df, config)

    processed_path = resolve_path(config, config["data"]["processed_path"])
    ensure_directory(processed_path.parent)
    processed_df.to_csv(processed_path, index=False)

    summary = {
        "raw_shape": {
            "n_rows": int(raw_df.shape[0]),
            "n_columns": int(raw_df.shape[1]),
        },
        "standardized_shape": {
            "n_rows": int(df.shape[0]),
            "n_columns": int(df.shape[1]),
        },
        "processed_shape": {
            "n_rows": int(processed_df.shape[0]),
            "n_columns": int(processed_df.shape[1]),
        },
        "standardization": standardization_summary,
        "audit": audit_summary,
        "cleaning": cleaning_summary,
        "preprocessing": preprocessing_summary,
        "processed_path": str(processed_path),
    }

    summary_path = resolve_path(config, config["data"]["preprocessing_summary_path"])
    save_json(summary, summary_path)

    return processed_df, summary
