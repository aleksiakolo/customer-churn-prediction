from __future__ import annotations

from pathlib import Path

import pandas as pd

from churn.config import load_config, resolve_path
from churn.pipeline import run_data_audit, run_preprocessing_pipeline


def test_run_data_audit_saves_summary(config_file: Path) -> None:
    """Test that data audit pipeline runs and saves output.

    Args:
        config_file: Temporary YAML config file.
    """
    config = load_config(config_file)
    summary = run_data_audit(config_file)

    audit_path = resolve_path(config, config["data"]["audit_summary_path"])

    assert audit_path.exists()
    assert "standardization" in summary
    assert "audit" in summary
    assert summary["audit"]["shape"]["n_rows"] == 4


def test_run_preprocessing_pipeline_saves_processed_data(
    config_file: Path,
) -> None:
    """Test that preprocessing pipeline runs and saves processed data.

    Args:
        config_file: Temporary YAML config file.
    """
    config = load_config(config_file)
    processed_df, summary = run_preprocessing_pipeline(config_file)

    processed_path = resolve_path(config, config["data"]["processed_path"])
    summary_path = resolve_path(config, config["data"]["preprocessing_summary_path"])

    saved_df = pd.read_csv(processed_path)

    assert processed_path.exists()
    assert summary_path.exists()
    assert processed_df.shape[0] == 4
    assert saved_df.shape[0] == 4
    assert "gender_male" in processed_df.columns
    assert "payment_method_credit_card_automatic" in processed_df.columns
    assert "processed_path" in summary
