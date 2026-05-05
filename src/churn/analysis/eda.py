from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from churn.config import (
    Config,
    get_column_list,
    get_target_column,
    load_config,
    resolve_path,
)
from churn.data.loading import load_csv
from churn.utils import ensure_directory


def get_existing_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Keep only columns that exist in a DataFrame.

    Args:
        df: Input DataFrame.
        columns: Candidate column names.

    Returns:
        List of columns that exist in the DataFrame.
    """
    existing_columns = []

    for column in columns:
        if column in df.columns:
            existing_columns.append(column)

    return existing_columns


def get_scaled_numeric_columns(
    df: pd.DataFrame,
    numeric_columns: list[str],
) -> list[str]:
    """Find scaled numeric columns that exist in the DataFrame.

    Args:
        df: Input DataFrame.
        numeric_columns: Raw numeric column names.

    Returns:
        Existing scaled numeric column names.
    """
    scaled_columns = []

    for column in numeric_columns:
        scaled_column = f"{column}_scaled"

        if scaled_column in df.columns:
            scaled_columns.append(scaled_column)

    return scaled_columns


def churn_distribution(
    df: pd.DataFrame,
    target_column: str,
) -> pd.DataFrame:
    """Calculate churn class counts and percentages.

    Args:
        df: Input DataFrame.
        target_column: Name of the churn target column.

    Returns:
        DataFrame with target class counts and percentages.
    """
    counts = df[target_column].value_counts().rename("count")
    percentages = (
        df[target_column]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
        .rename("percent")
    )

    output = pd.concat([counts, percentages], axis=1)
    output.index.name = target_column

    return output.reset_index()


def numeric_summary(
    df: pd.DataFrame,
    numeric_columns: list[str],
) -> pd.DataFrame:
    """Create summary statistics for numeric columns.

    Args:
        df: Input DataFrame.
        numeric_columns: Numeric columns to summarize.

    Returns:
        Summary statistics table.
    """
    existing_columns = get_existing_columns(df, numeric_columns)

    if not existing_columns:
        return pd.DataFrame()

    return df[existing_columns].describe().T


def get_binary_feature_columns(
    df: pd.DataFrame,
    target_column: str,
    excluded_columns: list[str] | None = None,
) -> list[str]:
    """Identify binary feature columns.

    Args:
        df: Input DataFrame.
        target_column: Name of the target column.
        excluded_columns: Columns to exclude from consideration.

    Returns:
        List of binary feature columns.
    """
    if excluded_columns is None:
        excluded_columns = []

    excluded = set(excluded_columns)
    excluded.add(target_column)

    binary_columns = []

    for column in df.columns:
        if column in excluded:
            continue

        values = set(df[column].dropna().unique().tolist())

        if values.issubset({0, 1, False, True}):
            binary_columns.append(column)

    return binary_columns


def binary_churn_rate_summary(
    df: pd.DataFrame,
    target_column: str,
    binary_columns: list[str],
) -> pd.DataFrame:
    """Calculate churn-rate differences for binary features.

    Args:
        df: Input DataFrame.
        target_column: Name of the churn target column.
        binary_columns: Binary feature columns to summarize.

    Returns:
        DataFrame with churn rates when feature is absent or present.
    """
    rows = []

    for column in binary_columns:
        grouped = df.groupby(column)[target_column].mean()

        churn_rate_when_absent = None
        churn_rate_when_present = None

        if 0 in grouped.index:
            churn_rate_when_absent = float(grouped.loc[0])
        elif False in grouped.index:
            churn_rate_when_absent = float(grouped.loc[False])

        if 1 in grouped.index:
            churn_rate_when_present = float(grouped.loc[1])
        elif True in grouped.index:
            churn_rate_when_present = float(grouped.loc[True])

        difference = None

        if churn_rate_when_absent is not None and churn_rate_when_present is not None:
            difference = churn_rate_when_present - churn_rate_when_absent

        rows.append(
            {
                "feature": column,
                "churn_rate_when_absent": churn_rate_when_absent,
                "churn_rate_when_present": churn_rate_when_present,
                "difference": difference,
            }
        )

    output = pd.DataFrame(rows)

    if "difference" in output.columns:
        output = output.sort_values(by="difference", ascending=False)

    return output


def churn_rate_by_column(
    df: pd.DataFrame,
    target_column: str,
    group_column: str,
) -> pd.DataFrame:
    """Calculate churn rate by a grouping column.

    Args:
        df: Input DataFrame.
        target_column: Name of the churn target column.
        group_column: Column to group by.

    Returns:
        DataFrame with counts and churn rate by group.
    """
    if group_column not in df.columns:
        return pd.DataFrame()

    output = (
        df.groupby(group_column, observed=True)[target_column]
        .agg(["count", "mean"])
        .rename(columns={"mean": "churn_rate"})
        .reset_index()
    )

    return output


def churn_rate_by_binned_numeric(
    df: pd.DataFrame,
    target_column: str,
    numeric_column: str,
    bin_column: str,
    bins: list[float] | None = None,
    labels: list[str] | None = None,
    quantiles: int | None = None,
) -> pd.DataFrame:
    """Calculate churn rate across bins of a numeric column.

    Args:
        df: Input DataFrame.
        target_column: Name of the churn target column.
        numeric_column: Numeric column to bin.
        bin_column: Name for the temporary binned column.
        bins: Optional explicit bin boundaries.
        labels: Optional labels for explicit bins.
        quantiles: Optional number of quantile bins.

    Returns:
        DataFrame with count and churn rate by numeric bin.
    """
    if numeric_column not in df.columns:
        return pd.DataFrame()

    working_df = df.copy()

    if bins is not None:
        working_df[bin_column] = pd.cut(
            working_df[numeric_column],
            bins=bins,
            labels=labels,
        )
    elif quantiles is not None:
        working_df[bin_column] = pd.qcut(
            working_df[numeric_column],
            q=quantiles,
            duplicates="drop",
        )
    else:
        raise ValueError("Either bins or quantiles must be provided.")

    output = churn_rate_by_column(
        df=working_df,
        target_column=target_column,
        group_column=bin_column,
    )

    if not output.empty:
        output[bin_column] = output[bin_column].astype(str)

    return output


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute a correlation matrix for numeric columns.

    Args:
        df: Input DataFrame.

    Returns:
        Numeric correlation matrix.
    """
    numeric_columns = []

    for column in df.columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            numeric_columns.append(column)

    if not numeric_columns:
        return pd.DataFrame()

    return df[numeric_columns].corr()


def churn_correlation_summary(
    df: pd.DataFrame,
    target_column: str,
) -> pd.Series:
    """Calculate feature correlations with churn.

    Args:
        df: Input DataFrame.
        target_column: Name of the churn target column.

    Returns:
        Series of correlations sorted by absolute value.
    """
    corr = correlation_matrix(df)

    if corr.empty or target_column not in corr.columns:
        return pd.Series(dtype=float)

    output = corr[target_column].drop(target_column)
    output = output.sort_values(
        key=lambda series: series.abs(),
        ascending=False,
    )

    return output


def candidate_features_from_correlations(
    correlations: pd.Series,
    top_n: int = 15,
) -> list[str]:
    """Select candidate features from churn correlations.

    Args:
        correlations: Series of feature correlations with churn.
        top_n: Number of top features to return.

    Returns:
        Candidate feature names.
    """
    return correlations.head(top_n).index.tolist()


def build_eda_outputs(
    df: pd.DataFrame,
    config: Config,
) -> dict[str, Any]:
    """Build reusable EDA outputs for the churn project.

    Args:
        df: Processed churn DataFrame.
        config: Project configuration dictionary.

    Returns:
        Dictionary containing EDA tables and selected features.
    """
    target_column = get_target_column(config)
    numeric_columns = get_column_list(config, "numeric_columns")

    existing_numeric_columns = get_existing_columns(df, numeric_columns)
    scaled_numeric_columns = get_scaled_numeric_columns(df, numeric_columns)

    excluded_columns = existing_numeric_columns + scaled_numeric_columns
    binary_columns = get_binary_feature_columns(
        df=df,
        target_column=target_column,
        excluded_columns=excluded_columns,
    )

    eda_config = config.get("eda", {})
    top_n_features = int(eda_config.get("top_n_features", 15))

    tenure_bins = eda_config.get("tenure_bins", [-1, 6, 12, 24, 48, 72])
    tenure_labels = eda_config.get(
        "tenure_labels",
        ["0-6", "7-12", "13-24", "25-48", "49-72"],
    )
    monthly_quantiles = int(eda_config.get("monthly_charges_quantiles", 5))

    churn_corr = churn_correlation_summary(df, target_column)
    candidate_features = candidate_features_from_correlations(
        churn_corr,
        top_n=top_n_features,
    )

    outputs = {
        "churn_distribution": churn_distribution(df, target_column),
        "numeric_summary": numeric_summary(
            df,
            existing_numeric_columns + scaled_numeric_columns,
        ),
        "binary_churn_rates": binary_churn_rate_summary(
            df=df,
            target_column=target_column,
            binary_columns=binary_columns,
        ),
        "contract_churn_rates": churn_rate_by_column(
            df=df,
            target_column=target_column,
            group_column="contract",
        ),
        "tenure_churn_rates": churn_rate_by_binned_numeric(
            df=df,
            target_column=target_column,
            numeric_column="tenure",
            bin_column="tenure_bin",
            bins=tenure_bins,
            labels=tenure_labels,
        ),
        "monthly_charges_churn_rates": churn_rate_by_binned_numeric(
            df=df,
            target_column=target_column,
            numeric_column="monthly_charges",
            bin_column="monthly_charges_bin",
            quantiles=monthly_quantiles,
        ),
        "correlation_matrix": correlation_matrix(df),
        "churn_correlations": churn_corr,
        "candidate_features": candidate_features,
        "binary_feature_columns": binary_columns,
    }

    return outputs


def save_eda_outputs(
    eda_outputs: dict[str, Any],
    output_dir: str | Path,
) -> None:
    """Save EDA tables to CSV files.

    Args:
        eda_outputs: Dictionary returned by build_eda_outputs.
        output_dir: Directory where outputs should be saved.
    """
    output_path = ensure_directory(output_dir)

    for name, value in eda_outputs.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(output_path / f"{name}.csv", index=False)
        elif isinstance(value, pd.Series):
            value.to_csv(output_path / f"{name}.csv", header=["value"])
        elif isinstance(value, list):
            list_path = output_path / f"{name}.txt"

            with list_path.open("w", encoding="utf-8") as file:
                for item in value:
                    file.write(f"{item}\n")


def run_eda_summary(
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Load processed data, build EDA outputs, and save them.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing EDA outputs.
    """
    config = load_config(config_path)

    processed_path = resolve_path(config, config["data"]["processed_path"])
    df = load_csv(processed_path)

    eda_outputs = build_eda_outputs(df, config)

    eda_config = config.get("eda", {})
    output_dir = resolve_path(config, eda_config.get("output_dir", "outputs/eda"))
    save_eda_outputs(eda_outputs, output_dir)

    return eda_outputs
