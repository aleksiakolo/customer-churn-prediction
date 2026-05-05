from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

Config = dict[str, Any]


def load_config(config_path: str | Path = "configs/default.yaml") -> Config:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing project configuration values.
    """
    path = Path(config_path)

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if config is None:
        config = {}

    if "project" not in config:
        config["project"] = {}

    project_root = Path(config["project"].get("root", ".")).expanduser()

    if not project_root.is_absolute():
        project_root = (path.parent.parent / project_root).resolve()

    config["project"]["root"] = str(project_root)

    return config


def get_project_root(config: Config) -> Path:
    """Return the resolved project root from config.

    Args:
        config: Project configuration dictionary.

    Returns:
        Path to the project root.
    """
    return Path(config["project"]["root"])


def resolve_path(config: Config, path_value: str | Path) -> Path:
    """Resolve a path relative to the project root.

    Args:
        config: Project configuration dictionary.
        path_value: Relative or absolute path value.

    Returns:
        Resolved absolute path.
    """
    path = Path(path_value).expanduser()

    if path.is_absolute():
        return path

    return get_project_root(config) / path


def get_column_list(config: Config, key: str) -> list[str]:
    """Read a column list from the config file.

    Args:
        config: Project configuration dictionary.
        key: Name of the column-list key under the columns section.

    Returns:
        List of column names.
    """
    columns = config.get("columns", {})
    values = columns.get(key, [])

    return list(values)


def get_target_column(config: Config) -> str:
    """Read the target column name from config.

    Args:
        config: Project configuration dictionary.

    Returns:
        Target column name.
    """
    data_config = config.get("data", {})

    return str(data_config.get("target_column", "Churn"))


def get_id_column(config: Config) -> str:
    """Read the identifier column name from config.

    Args:
        config: Project configuration dictionary.

    Returns:
        Identifier column name.
    """
    data_config = config.get("data", {})

    return str(data_config.get("id_column", "customerID"))
