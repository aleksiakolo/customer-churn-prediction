from __future__ import annotations

import pandas as pd

from churn.analysis.metrics import (
    evaluate_classifier,
    evaluate_many_classifiers,
    metrics_to_dataframe,
)


def test_evaluate_classifier_with_probabilities() -> None:
    """Test classifier metric calculation with probabilities.

    Args:
        None.
    """
    y_true = pd.Series([0, 1, 0, 1])
    y_pred = pd.Series([0, 1, 0, 0])
    y_proba = pd.Series([0.1, 0.8, 0.2, 0.4])

    metrics = evaluate_classifier(
        y_true=y_true,
        y_pred=y_pred,
        y_proba=y_proba,
        model_name="test_model",
    )

    assert metrics["model"] == "test_model"
    assert metrics["accuracy"] == 0.75
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5
    assert metrics["f1"] > 0
    assert "roc_auc" in metrics


def test_evaluate_classifier_without_probabilities() -> None:
    """Test classifier metric calculation without probabilities.

    Args:
        None.
    """
    y_true = pd.Series([0, 1, 0, 1])
    y_pred = pd.Series([0, 1, 1, 1])

    metrics = evaluate_classifier(
        y_true=y_true,
        y_pred=y_pred,
        model_name="no_proba_model",
    )

    assert metrics["model"] == "no_proba_model"
    assert "roc_auc" not in metrics


def test_evaluate_many_classifiers() -> None:
    """Test evaluation for multiple model predictions.

    Args:
        None.
    """
    y_true = pd.Series([0, 1, 0, 1])

    predictions = {
        "model_a": {
            "y_pred": pd.Series([0, 1, 0, 0]),
            "y_proba": pd.Series([0.1, 0.9, 0.2, 0.3]),
        },
        "model_b": {
            "y_pred": pd.Series([0, 1, 1, 1]),
            "y_proba": pd.Series([0.2, 0.8, 0.7, 0.9]),
        },
    }

    results = evaluate_many_classifiers(predictions, y_true)

    assert results.shape[0] == 2
    assert set(results["model"].tolist()) == {"model_a", "model_b"}
    assert "accuracy" in results.columns
    assert "roc_auc" in results.columns


def test_metrics_to_dataframe() -> None:
    """Test conversion of metric dictionary to DataFrame.

    Args:
        None.
    """
    metrics = {
        "model": "test",
        "accuracy": 0.8,
    }

    df = metrics_to_dataframe(metrics)

    assert df.shape == (1, 2)
    assert df.loc[0, "model"] == "test"
