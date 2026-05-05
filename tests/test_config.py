from __future__ import annotations

from pathlib import Path

from churn.config import (
    get_column_list,
    get_id_column,
    get_project_root,
    get_target_column,
    load_config,
    resolve_path,
)


def test_load_config_reads_yaml(config_file: Path) -> None:
    """Test that load_config reads the YAML file.

    Args:
        config_file: Temporary YAML config file.
    """
    config = load_config(config_file)

    assert config["project"]["name"] == "customer-churn-prediction"
    assert config["data"]["target_column"] == "churn"


def test_get_project_root_returns_path(config_file: Path) -> None:
    """Test that project root is returned as a Path.

    Args:
        config_file: Temporary YAML config file.
    """
    config = load_config(config_file)
    project_root = get_project_root(config)

    assert isinstance(project_root, Path)
    assert project_root.exists()


def test_resolve_path_uses_project_root(config_file: Path) -> None:
    """Test that relative paths are resolved from project root.

    Args:
        config_file: Temporary YAML config file.
    """
    config = load_config(config_file)
    resolved = resolve_path(config, "data/raw/customer_churn.csv")

    assert resolved.exists()
    assert resolved.name == "customer_churn.csv"


def test_get_column_list(sample_config: dict) -> None:
    """Test that column lists are read from config.

    Args:
        sample_config: Test configuration dictionary.
    """
    binary_columns = get_column_list(sample_config, "binary_columns")

    assert "partner" in binary_columns
    assert "churn" in binary_columns


def test_get_target_and_id_columns(sample_config: dict) -> None:
    """Test target and id column helpers.

    Args:
        sample_config: Test configuration dictionary.
    """
    assert get_target_column(sample_config) == "churn"
    assert get_id_column(sample_config) == "customer_id"
