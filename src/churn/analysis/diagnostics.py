from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def classify_error_type(y_true: int, y_pred: int) -> str:
    """Classify one prediction into a confusion-matrix error type.

    Args:
        y_true: True class label.
        y_pred: Predicted class label.

    Returns:
        Error type string.
    """
    if y_true == 0 and y_pred == 0:
        return "true_negative"

    if y_true == 0 and y_pred == 1:
        return "false_positive"

    if y_true == 1 and y_pred == 0:
        return "false_negative"

    return "true_positive"


def build_prediction_diagnostics(
    X: pd.DataFrame,
    y_true: pd.Series,
    y_pred: pd.Series,
    y_proba: pd.Series,
) -> pd.DataFrame:
    """Build row-level prediction diagnostics.

    Args:
        X: Feature matrix.
        y_true: True target values.
        y_pred: Predicted class labels.
        y_proba: Predicted positive-class probabilities.

    Returns:
        DataFrame with features, prediction outputs, and error type.
    """
    diagnostics = X.copy()
    diagnostics["y_true"] = y_true.to_numpy()
    diagnostics["y_pred"] = y_pred.to_numpy()
    diagnostics["y_proba"] = y_proba.to_numpy()

    error_types = []

    for true_value, pred_value in zip(
        diagnostics["y_true"], diagnostics["y_pred"], strict=False
    ):
        error_types.append(classify_error_type(int(true_value), int(pred_value)))

    diagnostics["error_type"] = error_types
    diagnostics["absolute_probability_error"] = np.abs(
        diagnostics["y_true"] - diagnostics["y_proba"]
    )

    return diagnostics


def error_type_summary(diagnostics: pd.DataFrame) -> pd.DataFrame:
    """Count prediction error types.

    Args:
        diagnostics: Row-level prediction diagnostics.

    Returns:
        DataFrame with error-type counts and percentages.
    """
    counts = diagnostics["error_type"].value_counts()
    percentages = diagnostics["error_type"].value_counts(normalize=True).mul(100)

    output = pd.DataFrame(
        {
            "count": counts,
            "percent": percentages.round(2),
        }
    )

    output.index.name = "error_type"

    return output.reset_index()


def top_errors(
    diagnostics: pd.DataFrame,
    error_type: str | None = None,
    n: int = 20,
) -> pd.DataFrame:
    """Return highest-confidence or largest-probability-error rows.

    Args:
        diagnostics: Row-level prediction diagnostics.
        error_type: Optional error type to filter to.
        n: Number of rows to return.

    Returns:
        Top diagnostic rows.
    """
    filtered = diagnostics.copy()

    if error_type is not None:
        filtered = filtered[filtered["error_type"] == error_type]

    return filtered.sort_values(
        by="absolute_probability_error",
        ascending=False,
    ).head(n)


def threshold_metrics_table(
    y_true: pd.Series,
    y_proba: pd.Series,
    threshold_min: float = 0.10,
    threshold_max: float = 0.90,
    threshold_step: float = 0.01,
) -> pd.DataFrame:
    """Calculate precision, recall, and F1 across thresholds.

    Args:
        y_true: True target values.
        y_proba: Predicted positive-class probabilities.
        threshold_min: Minimum threshold to evaluate.
        threshold_max: Maximum threshold to evaluate.
        threshold_step: Threshold step size.

    Returns:
        DataFrame with metrics by threshold.
    """
    thresholds = np.arange(
        threshold_min,
        threshold_max + threshold_step,
        threshold_step,
    )

    rows = []

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        rows.append(
            {
                "threshold": float(round(threshold, 4)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            }
        )

    return pd.DataFrame(rows)


def find_best_threshold(
    threshold_table: pd.DataFrame,
    metric: str = "f1",
) -> dict[str, float]:
    """Find the best threshold by a chosen metric.

    Args:
        threshold_table: Output from threshold_metrics_table.
        metric: Metric column to optimize.

    Returns:
        Dictionary containing best threshold and metric value.
    """
    best_index = threshold_table[metric].idxmax()
    best_row = threshold_table.loc[best_index]

    return {
        "threshold": float(best_row["threshold"]),
        metric: float(best_row[metric]),
    }


def calibration_table(
    y_true: pd.Series,
    y_proba: pd.Series,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Create a simple probability calibration table.

    Args:
        y_true: True target values.
        y_proba: Predicted positive-class probabilities.
        n_bins: Number of probability bins.

    Returns:
        DataFrame with mean predicted probability and observed churn rate.
    """
    data = pd.DataFrame(
        {
            "y_true": y_true.to_numpy(),
            "y_proba": y_proba.to_numpy(),
        }
    )

    data["probability_bin"] = pd.cut(
        data["y_proba"],
        bins=np.linspace(0, 1, n_bins + 1),
        include_lowest=True,
    )

    output = (
        data.groupby("probability_bin", observed=True)
        .agg(
            count=("y_true", "size"),
            mean_predicted_probability=("y_proba", "mean"),
            observed_churn_rate=("y_true", "mean"),
        )
        .reset_index()
    )

    output["probability_bin"] = output["probability_bin"].astype(str)

    return output


def combine_feature_importances(
    importances: dict[str, pd.Series],
) -> pd.DataFrame:
    """Combine feature-importance series from multiple models.

    Args:
        importances: Mapping from model name to feature-importance series.

    Returns:
        Combined feature importance table.
    """
    frames = []

    for model_name, importance in importances.items():
        frame = importance.reset_index()
        frame.columns = ["feature", "importance"]
        frame["model"] = model_name
        frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=["feature", "importance", "model"])

    return pd.concat(frames, ignore_index=True)
