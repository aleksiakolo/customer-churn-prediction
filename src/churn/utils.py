from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def ensure_directory(path: str | Path) -> Path:
    """Create a directory if it does not already exist.

    Args:
        path: Directory path to create.

    Returns:
        Created or existing directory path.
    """
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)

    return directory


def make_json_safe(value: Any) -> Any:
    """Convert common non-JSON Python objects into JSON-safe values.

    Args:
        value: Value to convert.

    Returns:
        JSON-safe value.
    """
    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}

    if isinstance(value, list):
        return [make_json_safe(item) for item in value]

    if isinstance(value, tuple):
        return [make_json_safe(item) for item in value]

    if isinstance(value, Path):
        return str(value)

    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            return str(value)

    return value


def save_json(data: dict[str, Any], path: str | Path) -> None:
    """Save a dictionary as a JSON file.

    Args:
        data: Dictionary to save.
        path: Output JSON path.
    """
    output_path = Path(path)
    ensure_directory(output_path.parent)

    safe_data = make_json_safe(data)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(safe_data, file, indent=2)
