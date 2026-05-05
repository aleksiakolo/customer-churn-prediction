from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from churn.config import (
    Config,
    get_column_list,
    get_target_column,
    load_config,
    resolve_path,
)
from churn.data.loading import load_csv
from churn.utils import ensure_directory, save_json


def select_modeling_feature_columns(
    df: pd.DataFrame,
    config: Config,
) -> tuple[list[str], list[str]]:
    """Select feature columns for modeling.

    Args:
        df: Processed churn DataFrame.
        config: Project configuration dictionary.

    Returns:
        Tuple of selected feature columns and dropped columns.
    """
    target_column = get_target_column(config)
    numeric_columns = get_column_list(config, "numeric_columns")
    identifier_columns = get_column_list(config, "identifier_columns")

    modeling_config = config.get("modeling_prep", {})
    drop_raw_numeric_if_scaled = bool(
        modeling_config.get("drop_raw_numeric_if_scaled", True)
    )

    columns_to_drop = []

    if target_column in df.columns:
        columns_to_drop.append(target_column)

    for column in identifier_columns:
        if column in df.columns and column not in columns_to_drop:
            columns_to_drop.append(column)

    if drop_raw_numeric_if_scaled:
        for column in numeric_columns:
            scaled_column = f"{column}_scaled"

            if column in df.columns and scaled_column in df.columns:
                columns_to_drop.append(column)

    extra_drop_columns = modeling_config.get("drop_columns", [])

    for column in extra_drop_columns:
        if column in df.columns and column not in columns_to_drop:
            columns_to_drop.append(column)

    feature_columns = []

    for column in df.columns:
        if column not in columns_to_drop:
            feature_columns.append(column)

    return feature_columns, columns_to_drop


def separate_features_and_target(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the feature matrix and target vector.

    Args:
        df: Processed churn DataFrame.
        feature_columns: Columns to use as model features.
        target_column: Name of the target column.

    Returns:
        Tuple containing feature matrix X and target vector y.
    """
    X = df[feature_columns].copy()
    y = df[target_column].copy()

    return X, y


def convert_bool_columns_to_int(X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Convert boolean feature columns to integer columns.

    Args:
        X: Feature matrix.

    Returns:
        Tuple of transformed feature matrix and converted column names.
    """
    transformed = X.copy()
    bool_columns = transformed.select_dtypes(include=["bool"]).columns.tolist()

    for column in bool_columns:
        transformed[column] = transformed[column].astype(int)

    return transformed, bool_columns


def get_non_numeric_columns(X: pd.DataFrame) -> list[str]:
    """Find non-numeric feature columns.

    Args:
        X: Feature matrix.

    Returns:
        List of non-numeric column names.
    """
    non_numeric_columns = []

    for column in X.columns:
        if not pd.api.types.is_numeric_dtype(X[column]):
            non_numeric_columns.append(column)

    return non_numeric_columns


def split_train_validation_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.15,
    validation_size_of_remaining: float = 0.20,
    random_state: int = 42,
) -> dict[str, pd.DataFrame | pd.Series]:
    """Create stratified train, validation, and test splits.

    Args:
        X: Feature matrix.
        y: Target vector.
        test_size: Fraction of full data to reserve for test.
        validation_size_of_remaining: Fraction of train-val data to reserve for validation.
        random_state: Random seed for reproducible splitting.

    Returns:
        Dictionary containing X_train, X_val, X_test, y_train, y_val, and y_test.
    """
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=validation_size_of_remaining,
        random_state=random_state,
        stratify=y_train_val,
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }


def split_target_distribution(
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Calculate target distribution across data splits.

    Args:
        y_train: Training target vector.
        y_val: Validation target vector.
        y_test: Test target vector.

    Returns:
        DataFrame with target percentages by split.
    """
    distribution = pd.DataFrame(
        {
            "train": y_train.value_counts(normalize=True).sort_index(),
            "val": y_val.value_counts(normalize=True).sort_index(),
            "test": y_test.value_counts(normalize=True).sort_index(),
        }
    )

    return distribution.mul(100).round(2)


def save_split_datasets(
    splits: dict[str, pd.DataFrame | pd.Series],
    output_dir: str | Path,
    target_column: str,
) -> dict[str, str]:
    """Save train, validation, and test split files.

    Args:
        splits: Dictionary containing split DataFrames and Series.
        output_dir: Base output directory.
        target_column: Name to use for target CSV column.

    Returns:
        Dictionary mapping split names to saved file paths.
    """
    base_dir = Path(output_dir)

    train_dir = ensure_directory(base_dir / "train")
    val_dir = ensure_directory(base_dir / "val")
    test_dir = ensure_directory(base_dir / "test")

    output_paths = {
        "X_train": train_dir / "X_train.csv",
        "y_train": train_dir / "y_train.csv",
        "X_val": val_dir / "X_val.csv",
        "y_val": val_dir / "y_val.csv",
        "X_test": test_dir / "X_test.csv",
        "y_test": test_dir / "y_test.csv",
    }

    X_train = splits["X_train"]
    X_val = splits["X_val"]
    X_test = splits["X_test"]
    y_train = splits["y_train"]
    y_val = splits["y_val"]
    y_test = splits["y_test"]

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a DataFrame.")

    if not isinstance(X_val, pd.DataFrame):
        raise TypeError("X_val must be a DataFrame.")

    if not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_test must be a DataFrame.")

    if not isinstance(y_train, pd.Series):
        raise TypeError("y_train must be a Series.")

    if not isinstance(y_val, pd.Series):
        raise TypeError("y_val must be a Series.")

    if not isinstance(y_test, pd.Series):
        raise TypeError("y_test must be a Series.")

    X_train.to_csv(output_paths["X_train"], index=False)
    X_val.to_csv(output_paths["X_val"], index=False)
    X_test.to_csv(output_paths["X_test"], index=False)

    y_train.to_frame(name=target_column).to_csv(output_paths["y_train"], index=False)
    y_val.to_frame(name=target_column).to_csv(output_paths["y_val"], index=False)
    y_test.to_frame(name=target_column).to_csv(output_paths["y_test"], index=False)

    return {name: str(path) for name, path in output_paths.items()}


def save_feature_columns(
    feature_columns: list[str],
    path: str | Path,
) -> None:
    """Save modeling feature names to a text file.

    Args:
        feature_columns: List of feature column names.
        path: Output path for the feature list file.
    """
    output_path = Path(path)
    ensure_directory(output_path.parent)

    with output_path.open("w", encoding="utf-8") as file:
        for column in feature_columns:
            file.write(f"{column}\n")


def build_split_summary(
    processed_path: str | Path,
    target_column: str,
    feature_columns: list[str],
    dropped_columns: list[str],
    converted_bool_columns: list[str],
    non_numeric_columns: list[str],
    splits: dict[str, pd.DataFrame | pd.Series],
    split_distribution: pd.DataFrame,
    random_state: int,
    test_size: float,
    validation_size_of_remaining: float,
    saved_paths: dict[str, str],
) -> dict[str, Any]:
    """Build a summary dictionary for modeling preparation.

    Args:
        processed_path: Path to the processed dataset.
        target_column: Name of the target column.
        feature_columns: Selected feature columns.
        dropped_columns: Columns dropped from modeling features.
        converted_bool_columns: Boolean columns converted to integers.
        non_numeric_columns: Non-numeric feature columns after processing.
        splits: Dictionary containing data splits.
        split_distribution: Target distribution by split.
        random_state: Random seed used for splitting.
        test_size: Fraction of full data reserved for test.
        validation_size_of_remaining: Fraction of remaining data reserved for validation.
        saved_paths: Paths where split files were saved.

    Returns:
        Modeling preparation summary dictionary.
    """
    shapes = {}

    for name, value in splits.items():
        shapes[name] = list(value.shape)

    return {
        "processed_path": str(processed_path),
        "target_column": target_column,
        "random_state": random_state,
        "test_size": test_size,
        "validation_size_of_remaining": validation_size_of_remaining,
        "n_features": len(feature_columns),
        "feature_columns": feature_columns,
        "dropped_from_features": dropped_columns,
        "converted_bool_columns": converted_bool_columns,
        "non_numeric_columns": non_numeric_columns,
        "shapes": shapes,
        "target_distribution_percent": split_distribution.to_dict(),
        "saved_paths": saved_paths,
    }


def run_modeling_prep(
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Run feature selection, train-validation-test splitting, and saving.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Summary dictionary for modeling preparation.
    """
    config = load_config(config_path)

    target_column = get_target_column(config)
    modeling_config = config.get("modeling_prep", {})

    random_state = int(modeling_config.get("random_state", 42))
    test_size = float(modeling_config.get("test_size", 0.15))
    validation_size = float(modeling_config.get("validation_size_of_remaining", 0.20))
    convert_bool_to_int = bool(modeling_config.get("convert_bool_to_int", True))

    processed_path = resolve_path(config, config["data"]["processed_path"])
    df = load_csv(processed_path)

    feature_columns, dropped_columns = select_modeling_feature_columns(df, config)
    X, y = separate_features_and_target(df, feature_columns, target_column)

    converted_bool_columns = []

    if convert_bool_to_int:
        X, converted_bool_columns = convert_bool_columns_to_int(X)

    non_numeric_columns = get_non_numeric_columns(X)

    if non_numeric_columns:
        raise ValueError(
            "Non-numeric feature columns remain after preprocessing: "
            f"{non_numeric_columns}"
        )

    splits = split_train_validation_test(
        X=X,
        y=y,
        test_size=test_size,
        validation_size_of_remaining=validation_size,
        random_state=random_state,
    )

    y_train = splits["y_train"]
    y_val = splits["y_val"]
    y_test = splits["y_test"]

    if not isinstance(y_train, pd.Series):
        raise TypeError("y_train must be a Series.")

    if not isinstance(y_val, pd.Series):
        raise TypeError("y_val must be a Series.")

    if not isinstance(y_test, pd.Series):
        raise TypeError("y_test must be a Series.")

    split_distribution = split_target_distribution(
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )

    split_output_dir = resolve_path(
        config,
        modeling_config.get("split_output_dir", "data/processed"),
    )

    saved_paths = save_split_datasets(
        splits=splits,
        output_dir=split_output_dir,
        target_column=target_column,
    )

    output_dir = resolve_path(
        config,
        modeling_config.get("output_dir", "outputs/modeling_prep"),
    )
    ensure_directory(output_dir)

    feature_list_filename = modeling_config.get(
        "feature_list_filename",
        "feature_columns.txt",
    )
    split_summary_filename = modeling_config.get(
        "split_summary_filename",
        "split_summary.json",
    )

    feature_list_path = output_dir / feature_list_filename
    split_summary_path = output_dir / split_summary_filename

    save_feature_columns(feature_columns, feature_list_path)

    summary = build_split_summary(
        processed_path=processed_path,
        target_column=target_column,
        feature_columns=feature_columns,
        dropped_columns=dropped_columns,
        converted_bool_columns=converted_bool_columns,
        non_numeric_columns=non_numeric_columns,
        splits=splits,
        split_distribution=split_distribution,
        random_state=random_state,
        test_size=test_size,
        validation_size_of_remaining=validation_size,
        saved_paths=saved_paths,
    )

    save_json(summary, split_summary_path)

    summary["feature_list_path"] = str(feature_list_path)
    summary["split_summary_path"] = str(split_summary_path)

    return summary
