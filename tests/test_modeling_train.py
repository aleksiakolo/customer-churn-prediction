from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from churn.config import load_config
from churn.modeling.train import (
    build_advanced_models,
    build_logistic_regression_model,
    build_mlp_model,
    build_random_forest_model,
    build_xgboost_model,
    fit_model,
    load_modeling_splits,
    logistic_regression_coefficients,
    predict_labels_and_probabilities,
    predict_multiple_models,
    run_baseline_modeling,
    train_and_evaluate_model,
    train_multiple_models,
    tree_feature_importance,
)


@pytest.fixture()
def modeling_config(tmp_path: Path) -> dict[str, Any]:
    """Create a temporary modeling config.

    Args:
        tmp_path: Temporary pytest path.

    Returns:
        Modeling config dictionary.
    """
    return {
        "project": {
            "name": "customer-churn-prediction",
            "root": str(tmp_path),
        },
        "modeling_prep": {
            "split_output_dir": "data/processed",
        },
        "modeling": {
            "output_dir": "outputs/modeling",
            "logistic_regression": {
                "max_iter": 200,
                "random_state": 42,
            },
            "random_forest": {
                "n_estimators": 10,
                "max_depth": 3,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "random_state": 42,
                "class_weight": "balanced",
            },
            "xgboost": {
                "n_estimators": 10,
                "learning_rate": 0.1,
                "max_depth": 2,
                "subsample": 1.0,
                "colsample_bytree": 1.0,
                "random_state": 42,
                "eval_metric": "logloss",
            },
            "mlp": {
                "hidden_layer_sizes": [4],
                "activation": "relu",
                "solver": "adam",
                "alpha": 0.001,
                "batch_size": 4,
                "learning_rate_init": 0.001,
                "max_iter": 20,
                "random_state": 42,
            },
        },
    }


@pytest.fixture()
def small_modeling_data() -> tuple[pd.DataFrame, pd.Series]:
    """Create a small binary classification dataset.

    Args:
        None.

    Returns:
        Tuple of feature matrix and target vector.
    """
    X = pd.DataFrame(
        {
            "feature_a": [0, 0, 1, 1, 0, 1, 0, 1],
            "feature_b": [0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.95],
            "feature_c": [1, 1, 0, 0, 1, 0, 1, 0],
        }
    )
    y = pd.Series([0, 0, 1, 1, 0, 1, 0, 1], name="churn")

    return X, y


@pytest.fixture()
def modeling_config_file(
    tmp_path: Path,
    modeling_config: dict[str, Any],
    small_modeling_data: tuple[pd.DataFrame, pd.Series],
) -> Path:
    """Create split CSVs and a config file.

    Args:
        tmp_path: Temporary pytest path.
        modeling_config: Modeling config dictionary.
        small_modeling_data: Small modeling dataset.

    Returns:
        Path to temporary config file.
    """
    X, y = small_modeling_data

    train_dir = tmp_path / "data" / "processed" / "train"
    val_dir = tmp_path / "data" / "processed" / "val"
    test_dir = tmp_path / "data" / "processed" / "test"

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    X.iloc[:4].to_csv(train_dir / "X_train.csv", index=False)
    y.iloc[:4].to_frame(name="churn").to_csv(train_dir / "y_train.csv", index=False)

    X.iloc[4:6].to_csv(val_dir / "X_val.csv", index=False)
    y.iloc[4:6].to_frame(name="churn").to_csv(val_dir / "y_val.csv", index=False)

    X.iloc[6:].to_csv(test_dir / "X_test.csv", index=False)
    y.iloc[6:].to_frame(name="churn").to_csv(test_dir / "y_test.csv", index=False)

    config_dir = tmp_path / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    config_path = config_dir / "default.yaml"

    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(modeling_config, file)

    return config_path


def test_load_modeling_splits(modeling_config_file: Path) -> None:
    """Test split loading from config.

    Args:
        modeling_config_file: Temporary config file.
    """
    config = load_config(modeling_config_file)
    splits = load_modeling_splits(config)

    assert splits["X_train"].shape == (4, 3)
    assert splits["X_val"].shape == (2, 3)
    assert splits["X_test"].shape == (2, 3)


def test_build_logistic_regression_model(modeling_config: dict[str, Any]) -> None:
    """Test baseline model construction.

    Args:
        modeling_config: Modeling config dictionary.
    """
    model = build_logistic_regression_model(modeling_config)

    assert model.max_iter == 200
    assert model.random_state == 42


def test_fit_and_predict_logistic_model(
    modeling_config: dict[str, Any],
    small_modeling_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Test fitting and predicting with Logistic Regression.

    Args:
        modeling_config: Modeling config dictionary.
        small_modeling_data: Small modeling dataset.
    """
    X, y = small_modeling_data
    model = build_logistic_regression_model(modeling_config)
    model = fit_model(model, X, y)

    y_pred, y_proba = predict_labels_and_probabilities(model, X)

    assert len(y_pred) == len(y)
    assert len(y_proba) == len(y)
    assert y_proba.between(0, 1).all()


def test_train_and_evaluate_model(
    modeling_config: dict[str, Any],
    small_modeling_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Test single-model training and evaluation.

    Args:
        modeling_config: Modeling config dictionary.
        small_modeling_data: Small modeling dataset.
    """
    X, y = small_modeling_data
    model = build_logistic_regression_model(modeling_config)

    result = train_and_evaluate_model(
        model=model,
        model_name="logistic_regression",
        X_train=X,
        y_train=y,
        X_eval=X,
        y_eval=y,
    )

    assert "model" in result
    assert "metrics" in result
    assert result["metrics"]["model"] == "logistic_regression"


def test_logistic_regression_coefficients(
    modeling_config: dict[str, Any],
    small_modeling_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Test coefficient extraction.

    Args:
        modeling_config: Modeling config dictionary.
        small_modeling_data: Small modeling dataset.
    """
    X, y = small_modeling_data
    model = build_logistic_regression_model(modeling_config)
    model = fit_model(model, X, y)

    coefficients = logistic_regression_coefficients(model, X.columns.tolist())

    assert isinstance(coefficients, pd.Series)
    assert set(coefficients.index.tolist()) == set(X.columns.tolist())


def test_random_forest_importance(
    modeling_config: dict[str, Any],
    small_modeling_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Test Random Forest construction and feature importance.

    Args:
        modeling_config: Modeling config dictionary.
        small_modeling_data: Small modeling dataset.
    """
    X, y = small_modeling_data
    model = build_random_forest_model(modeling_config)
    model = fit_model(model, X, y)

    importances = tree_feature_importance(model, X.columns.tolist())

    assert isinstance(importances, pd.Series)
    assert len(importances) == X.shape[1]


def test_build_mlp_model(modeling_config: dict[str, Any]) -> None:
    """Test MLP model construction.

    Args:
        modeling_config: Modeling config dictionary.
    """
    model = build_mlp_model(modeling_config)

    assert model.hidden_layer_sizes == (4,)
    assert model.max_iter == 20


def test_build_xgboost_model(modeling_config: dict[str, Any]) -> None:
    """Test XGBoost model construction.

    Args:
        modeling_config: Modeling config dictionary.
    """
    pytest.importorskip("xgboost")

    model = build_xgboost_model(modeling_config)

    assert model is not None


def test_train_and_predict_multiple_models(
    modeling_config: dict[str, Any],
    small_modeling_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Test training and predicting with multiple models.

    Args:
        modeling_config: Modeling config dictionary.
        small_modeling_data: Small modeling dataset.
    """
    X, y = small_modeling_data

    models = {
        "logistic_regression": build_logistic_regression_model(modeling_config),
        "random_forest": build_random_forest_model(modeling_config),
    }

    fitted_models = train_multiple_models(models, X, y)
    predictions = predict_multiple_models(fitted_models, X)

    assert set(fitted_models.keys()) == {"logistic_regression", "random_forest"}
    assert set(predictions.keys()) == {"logistic_regression", "random_forest"}


def test_build_advanced_models(modeling_config: dict[str, Any]) -> None:
    """Test advanced model construction.

    Args:
        modeling_config: Modeling config dictionary.
    """
    pytest.importorskip("xgboost")

    models = build_advanced_models(modeling_config)

    assert "random_forest" in models
    assert "xgboost" in models
    assert "neural_network" in models


def test_run_baseline_modeling(modeling_config_file: Path) -> None:
    """Test full baseline modeling pipeline.

    Args:
        modeling_config_file: Temporary config file.
    """
    results = run_baseline_modeling(modeling_config_file)

    assert "validation_metrics" in results
    assert "test_metrics" in results
    assert "coefficients" in results
