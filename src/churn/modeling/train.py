from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from churn.analysis.metrics import evaluate_classifier, evaluate_many_classifiers
from churn.config import Config, load_config, resolve_path
from churn.utils import ensure_directory, save_json


def load_modeling_splits(
    config: Config,
) -> dict[str, pd.DataFrame | pd.Series]:
    """Load train, validation, and test split files.

    Args:
        config: Project configuration dictionary.

    Returns:
        Dictionary containing X_train, X_val, X_test, y_train, y_val, and y_test.
    """
    modeling_prep_config = config.get("modeling_prep", {})
    split_output_dir = resolve_path(
        config,
        modeling_prep_config.get("split_output_dir", "data/processed"),
    )

    train_dir = split_output_dir / "train"
    val_dir = split_output_dir / "val"
    test_dir = split_output_dir / "test"

    X_train = pd.read_csv(train_dir / "X_train.csv")
    y_train = pd.read_csv(train_dir / "y_train.csv").squeeze()

    X_val = pd.read_csv(val_dir / "X_val.csv")
    y_val = pd.read_csv(val_dir / "y_val.csv").squeeze()

    X_test = pd.read_csv(test_dir / "X_test.csv")
    y_test = pd.read_csv(test_dir / "y_test.csv").squeeze()

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }


def build_logistic_regression_model(config: Config) -> LogisticRegression:
    """Build the baseline Logistic Regression model.

    Args:
        config: Project configuration dictionary.

    Returns:
        Logistic Regression classifier.
    """
    modeling_config = config.get("modeling", {})
    params = modeling_config.get("logistic_regression", {})

    max_iter = int(params.get("max_iter", 1000))
    random_state = params.get("random_state")

    return LogisticRegression(
        max_iter=max_iter,
        random_state=random_state,
    )


def build_random_forest_model(config: Config) -> RandomForestClassifier:
    """Build a Random Forest classifier.

    Args:
        config: Project configuration dictionary.

    Returns:
        Random Forest classifier.
    """
    modeling_config = config.get("modeling", {})
    params = modeling_config.get("random_forest", {})

    return RandomForestClassifier(
        n_estimators=int(params.get("n_estimators", 300)),
        max_depth=params.get("max_depth"),
        min_samples_split=int(params.get("min_samples_split", 5)),
        min_samples_leaf=int(params.get("min_samples_leaf", 2)),
        random_state=int(params.get("random_state", 42)),
        class_weight=params.get("class_weight", "balanced"),
    )


def build_xgboost_model(config: Config) -> Any:
    """Build an XGBoost classifier.

    Args:
        config: Project configuration dictionary.

    Returns:
        XGBoost classifier.
    """
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "xgboost is required for the XGBoost model. "
            "Install it with `pip install xgboost`."
        ) from exc

    modeling_config = config.get("modeling", {})
    params = modeling_config.get("xgboost", {})

    return XGBClassifier(
        n_estimators=int(params.get("n_estimators", 300)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        max_depth=int(params.get("max_depth", 4)),
        subsample=float(params.get("subsample", 0.9)),
        colsample_bytree=float(params.get("colsample_bytree", 0.9)),
        random_state=int(params.get("random_state", 42)),
        eval_metric=params.get("eval_metric", "logloss"),
        min_child_weight=int(params.get("min_child_weight", 1)),
        gamma=float(params.get("gamma", 0)),
        reg_alpha=float(params.get("reg_alpha", 0)),
        reg_lambda=float(params.get("reg_lambda", 1.0)),
    )


def build_mlp_model(config: Config) -> MLPClassifier:
    """Build a Multi-Layer Perceptron classifier.

    Args:
        config: Project configuration dictionary.

    Returns:
        MLP classifier.
    """
    modeling_config = config.get("modeling", {})
    params = modeling_config.get("mlp", {})

    hidden_layer_sizes = params.get("hidden_layer_sizes", [64, 32])

    return MLPClassifier(
        hidden_layer_sizes=tuple(hidden_layer_sizes),
        activation=params.get("activation", "relu"),
        solver=params.get("solver", "adam"),
        alpha=float(params.get("alpha", 0.001)),
        batch_size=int(params.get("batch_size", 32)),
        learning_rate_init=float(params.get("learning_rate_init", 0.001)),
        max_iter=int(params.get("max_iter", 500)),
        random_state=int(params.get("random_state", 42)),
        early_stopping=bool(params.get("early_stopping", False)),
        validation_fraction=float(params.get("validation_fraction", 0.1)),
    )


def build_advanced_models(config: Config) -> dict[str, Any]:
    """Build advanced churn models.

    Args:
        config: Project configuration dictionary.

    Returns:
        Dictionary mapping model names to estimators.
    """
    return {
        "random_forest": build_random_forest_model(config),
        "xgboost": build_xgboost_model(config),
        "neural_network": build_mlp_model(config),
    }


def fit_model(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Any:
    """Fit a model on training data.

    Args:
        model: Model object with a fit method.
        X_train: Training features.
        y_train: Training labels.

    Returns:
        Fitted model.
    """
    model.fit(X_train, y_train)

    return model


def predict_labels_and_probabilities(
    model: Any,
    X: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Generate class labels and positive-class probabilities.

    Args:
        model: Fitted classifier.
        X: Feature matrix.

    Returns:
        Tuple of predicted labels and predicted probabilities.
    """
    y_pred = pd.Series(model.predict(X), index=X.index, name="prediction")

    if hasattr(model, "predict_proba"):
        y_proba_values = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        decision_values = model.decision_function(X)
        y_proba_values = decision_values
    else:
        y_proba_values = y_pred

    y_proba = pd.Series(
        y_proba_values,
        index=X.index,
        name="probability",
    )

    return y_pred, y_proba


def train_and_evaluate_model(
    model: Any,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
) -> dict[str, Any]:
    """Train one model and evaluate it on an evaluation set.

    Args:
        model: Model object with fit and predict methods.
        model_name: Name of the model.
        X_train: Training features.
        y_train: Training labels.
        X_eval: Evaluation features.
        y_eval: Evaluation labels.

    Returns:
        Dictionary with model, predictions, probabilities, and metrics.
    """
    fitted_model = fit_model(model, X_train, y_train)
    y_pred, y_proba = predict_labels_and_probabilities(fitted_model, X_eval)

    metrics = evaluate_classifier(
        y_true=y_eval,
        y_pred=y_pred,
        y_proba=y_proba,
        model_name=model_name,
    )

    return {
        "model": fitted_model,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "metrics": metrics,
    }


def train_multiple_models(
    models: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, Any]:
    """Train multiple models.

    Args:
        models: Dictionary mapping model names to model objects.
        X_train: Training features.
        y_train: Training labels.

    Returns:
        Dictionary mapping model names to fitted models.
    """
    fitted_models = {}

    for model_name, model in models.items():
        fitted_models[model_name] = fit_model(model, X_train, y_train)

    return fitted_models


def predict_multiple_models(
    models: dict[str, Any],
    X: pd.DataFrame,
) -> dict[str, dict[str, pd.Series]]:
    """Generate predictions for multiple fitted models.

    Args:
        models: Dictionary mapping model names to fitted models.
        X: Feature matrix.

    Returns:
        Dictionary mapping model names to prediction outputs.
    """
    predictions = {}

    for model_name, model in models.items():
        y_pred, y_proba = predict_labels_and_probabilities(model, X)

        predictions[model_name] = {
            "y_pred": y_pred,
            "y_proba": y_proba,
        }

    return predictions


def logistic_regression_coefficients(
    model: LogisticRegression,
    feature_names: list[str],
) -> pd.Series:
    """Extract Logistic Regression coefficients.

    Args:
        model: Fitted Logistic Regression model.
        feature_names: Feature names matching model input order.

    Returns:
        Coefficients indexed by feature name.
    """
    coefficients = pd.Series(
        model.coef_[0],
        index=feature_names,
        name="coefficient",
    )

    return coefficients.sort_values()


def tree_feature_importance(
    model: Any,
    feature_names: list[str],
) -> pd.Series:
    """Extract tree-model feature importances.

    Args:
        model: Fitted model with feature_importances_.
        feature_names: Feature names matching model input order.

    Returns:
        Feature importances indexed by feature name.
    """
    if not hasattr(model, "feature_importances_"):
        raise AttributeError("Model does not expose feature_importances_.")

    importances = pd.Series(
        model.feature_importances_,
        index=feature_names,
        name="importance",
    )

    return importances.sort_values()


def save_modeling_outputs(
    metrics: dict[str, Any] | pd.DataFrame,
    output_dir: str | Path,
    filename: str,
) -> Path:
    """Save model metrics to disk.

    Args:
        metrics: Metrics dictionary or DataFrame.
        output_dir: Directory where metrics should be saved.
        filename: Output filename.

    Returns:
        Path to saved file.
    """
    output_path = ensure_directory(output_dir) / filename

    if isinstance(metrics, pd.DataFrame):
        metrics.to_csv(output_path, index=False)
    else:
        save_json(metrics, output_path)

    return output_path


def run_baseline_modeling(
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Run baseline Logistic Regression modeling.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary with fitted model, metrics, and coefficients.
    """
    config = load_config(config_path)
    splits = load_modeling_splits(config)

    X_train = splits["X_train"]
    y_train = splits["y_train"]
    X_val = splits["X_val"]
    y_val = splits["y_val"]
    X_test = splits["X_test"]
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

    model = build_logistic_regression_model(config)
    model = fit_model(model, X_train, y_train)

    y_val_pred, y_val_proba = predict_labels_and_probabilities(model, X_val)
    y_test_pred, y_test_proba = predict_labels_and_probabilities(model, X_test)

    val_metrics = evaluate_classifier(
        y_true=y_val,
        y_pred=y_val_pred,
        y_proba=y_val_proba,
        model_name="logistic_regression_validation",
    )
    test_metrics = evaluate_classifier(
        y_true=y_test,
        y_pred=y_test_pred,
        y_proba=y_test_proba,
        model_name="logistic_regression_test",
    )

    coefficients = logistic_regression_coefficients(
        model,
        feature_names=X_train.columns.tolist(),
    )

    modeling_config = config.get("modeling", {})
    output_dir = resolve_path(
        config, modeling_config.get("output_dir", "outputs/modeling")
    )
    ensure_directory(output_dir)

    save_json(val_metrics, output_dir / "baseline_validation_metrics.json")
    save_json(test_metrics, output_dir / "baseline_test_metrics.json")
    coefficients.to_csv(output_dir / "baseline_logistic_coefficients.csv")

    return {
        "model": model,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "y_val_pred": y_val_pred,
        "y_val_proba": y_val_proba,
        "y_test_pred": y_test_pred,
        "y_test_proba": y_test_proba,
        "coefficients": coefficients,
    }


def run_advanced_models(
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Run Random Forest, XGBoost, and Neural Network modeling.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary with fitted models, predictions, metrics, and importances.
    """
    config = load_config(config_path)
    splits = load_modeling_splits(config)

    X_train = splits["X_train"]
    y_train = splits["y_train"]
    X_val = splits["X_val"]
    y_val = splits["y_val"]

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a DataFrame.")
    if not isinstance(X_val, pd.DataFrame):
        raise TypeError("X_val must be a DataFrame.")
    if not isinstance(y_train, pd.Series):
        raise TypeError("y_train must be a Series.")
    if not isinstance(y_val, pd.Series):
        raise TypeError("y_val must be a Series.")

    models = build_advanced_models(config)
    fitted_models = train_multiple_models(models, X_train, y_train)
    predictions = predict_multiple_models(fitted_models, X_val)

    results = evaluate_many_classifiers(
        predictions=predictions,
        y_true=y_val,
    )

    importances = {}

    for model_name in ["random_forest", "xgboost"]:
        model = fitted_models[model_name]
        importances[model_name] = tree_feature_importance(
            model,
            feature_names=X_train.columns.tolist(),
        )

    modeling_config = config.get("modeling", {})
    output_dir = resolve_path(
        config, modeling_config.get("output_dir", "outputs/modeling")
    )
    ensure_directory(output_dir)

    results.to_csv(output_dir / "advanced_validation_metrics.csv", index=False)

    for model_name, importance in importances.items():
        importance.to_csv(output_dir / f"{model_name}_feature_importance.csv")

    return {
        "models": fitted_models,
        "predictions": predictions,
        "validation_results": results,
        "feature_importances": importances,
    }
