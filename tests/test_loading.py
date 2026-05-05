from __future__ import annotations

from pathlib import Path

import pandas as pd

from churn.config import load_config
from churn.data.loading import (
    build_data_dictionary,
    build_initial_intake_summary,
    build_variable_type_table,
    get_churn_distribution,
    get_feature_groups,
    load_churn_data,
    summarize_dataframe,
)


def test_load_churn_data(config_file: Path) -> None:
    """Test loading churn data through config.

    Args:
        config_file: Temporary YAML config file.
    """
    config = load_config(config_file)
    df = load_churn_data(config)

    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] == 4
    assert "customerID" in df.columns


def test_summarize_dataframe(standardized_churn_df: pd.DataFrame) -> None:
    """Test structural DataFrame summary.

    Args:
        standardized_churn_df: Standardized test DataFrame.
    """
    summary = summarize_dataframe(standardized_churn_df)

    assert summary["n_rows"] == 4
    assert summary["n_columns"] == 21
    assert "churn" in summary["columns"]
    assert "dtypes" in summary


def test_get_feature_groups(sample_config: dict) -> None:
    """Test feature group extraction from config.

    Args:
        sample_config: Test configuration dictionary.
    """
    feature_groups = get_feature_groups(sample_config)

    assert "demographics" in feature_groups
    assert "billing" in feature_groups
    assert "churn" in feature_groups["target"]


def test_build_data_dictionary(standardized_churn_df: pd.DataFrame) -> None:
    """Test data dictionary creation.

    Args:
        standardized_churn_df: Standardized test DataFrame.
    """
    data_dictionary = build_data_dictionary(standardized_churn_df)

    assert "feature" in data_dictionary.columns
    assert "draft_interpretation" in data_dictionary.columns
    assert data_dictionary.shape[0] == standardized_churn_df.shape[1]


def test_build_variable_type_table(standardized_churn_df: pd.DataFrame) -> None:
    """Test variable type table creation.

    Args:
        standardized_churn_df: Standardized test DataFrame.
    """
    variable_types = build_variable_type_table(standardized_churn_df)

    assert "feature" in variable_types.columns
    assert "likely_type" in variable_types.columns
    assert "target_binary" in variable_types["likely_type"].values


def test_get_churn_distribution(standardized_churn_df: pd.DataFrame) -> None:
    """Test target class distribution calculation.

    Args:
        standardized_churn_df: Standardized test DataFrame.
    """
    distribution = get_churn_distribution(standardized_churn_df, "churn")

    assert set(distribution["churn"].tolist()) == {"Yes", "No"}
    assert distribution["count"].sum() == 4


def test_build_initial_intake_summary(
    standardized_churn_df: pd.DataFrame,
    sample_config: dict,
) -> None:
    """Test initial intake summary.

    Args:
        standardized_churn_df: Standardized test DataFrame.
        sample_config: Test configuration dictionary.
    """
    summary = build_initial_intake_summary(standardized_churn_df, sample_config)

    assert "structure" in summary
    assert "feature_groups" in summary
    assert "target_distribution" in summary
