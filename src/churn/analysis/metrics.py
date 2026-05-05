from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classifier(
    y_true: pd.Series,
    y_pred: pd.Series,
    y_proba: pd.Series | None = None,
    model_name: str = "model",
) -> dict[str, Any]:
    """Evaluate a binary classification model.

    Args:
        y_true: True target values.
        y_pred: Predicted class labels.
        y_proba: Predicted positive-class probabilities.
        model_name: Name of the model being evaluated.

    Returns:
        Dictionary with classification metrics.
    """
    metrics = {
        "model": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))

    return metrics


def evaluate_many_classifiers(
    predictions: dict[str, dict[str, pd.Series]],
    y_true: pd.Series,
) -> pd.DataFrame:
    """Evaluate several model prediction outputs.

    Args:
        predictions: Dictionary mapping model names to prediction dictionaries.
        y_true: True target values.

    Returns:
        DataFrame with one row per model.
    """
    rows = []

    for model_name, prediction_values in predictions.items():
        y_pred = prediction_values["y_pred"]
        y_proba = prediction_values.get("y_proba")

        row = evaluate_classifier(
            y_true=y_true,
            y_pred=y_pred,
            y_proba=y_proba,
            model_name=model_name,
        )
        rows.append(row)

    return pd.DataFrame(rows)


def metrics_to_dataframe(metrics: dict[str, Any]) -> pd.DataFrame:
    """Convert a metrics dictionary to a single-row DataFrame.

    Args:
        metrics: Metrics dictionary.

    Returns:
        Single-row metrics DataFrame.
    """
    return pd.DataFrame([metrics])
