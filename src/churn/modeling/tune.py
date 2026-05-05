from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from churn.analysis.metrics import evaluate_classifier
from churn.config import Config, load_config, resolve_path
from churn.modeling.train import (
    build_logistic_regression_model,
    build_mlp_model,
    build_random_forest_model,
    build_xgboost_model,
    load_modeling_splits,
    predict_labels_and_probabilities,
)
from churn.utils import ensure_directory, save_json


def build_tunable_models(config: Config) -> dict[str, Any]:
    """Build all candidate models for hyperparameter tuning.

    Args:
        config: Project configuration dictionary.

    Returns:
        Dictionary mapping model names to unfitted model objects.
    """
    return {
        "logistic_regression": build_logistic_regression_model(config),
        "random_forest": build_random_forest_model(config),
        "xgboost": build_xgboost_model(config),
        "neural_network": build_mlp_model(config),
    }


def get_tuning_model_names(config: Config) -> list[str]:
    """Read model names to tune from config.

    Args:
        config: Project configuration dictionary.

    Returns:
        List of model names to tune.
    """
    tuning_config = config.get("tuning", {})

    return list(
        tuning_config.get(
            "model_names",
            ["logistic_regression", "random_forest", "xgboost"],
        )
    )


def get_param_grid(config: Config, model_name: str) -> dict[str, list[Any]]:
    """Read a model's hyperparameter grid from config.

    Args:
        config: Project configuration dictionary.
        model_name: Name of the model.

    Returns:
        Hyperparameter grid for the model.
    """
    tuning_config = config.get("tuning", {})
    all_grids = tuning_config.get("param_grids", {})

    return dict(all_grids.get(model_name, {}))


def run_model_search(
    model: Any,
    param_grid: dict[str, list[Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    scoring: str,
    cv: int,
    n_jobs: int,
    random_state: int,
    search_type: str,
    n_iter: int,
) -> GridSearchCV | RandomizedSearchCV:
    """Run grid search or randomized search for one model.

    Args:
        model: Unfitted model object.
        param_grid: Hyperparameter grid or distribution.
        X_train: Training feature matrix.
        y_train: Training target vector.
        scoring: Scikit-learn scoring metric.
        cv: Number of cross-validation folds.
        n_jobs: Number of parallel jobs.
        random_state: Random seed for randomized search.
        search_type: Either grid or randomized.
        n_iter: Number of randomized search iterations.

    Returns:
        Fitted search object.
    """
    if search_type == "grid":
        search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            return_train_score=True,
        )
    else:
        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            random_state=random_state,
            return_train_score=True,
        )

    search.fit(X_train, y_train)

    return search


def summarize_search_result(
    search: GridSearchCV | RandomizedSearchCV,
    model_name: str,
    validation_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Create a compact summary of one tuning result.

    Args:
        search: Fitted search object.
        model_name: Name of the tuned model.
        validation_metrics: Validation metrics for the best estimator.

    Returns:
        Summary dictionary.
    """
    summary = {
        "model": model_name,
        "best_cv_score": float(search.best_score_),
        "best_params": search.best_params_,
    }

    for key, value in validation_metrics.items():
        if key == "model":
            continue

        summary[f"validation_{key}"] = value

    return summary


def search_results_to_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert tuning result rows into a DataFrame.

    Args:
        rows: List of tuning summary dictionaries.

    Returns:
        Tuning results DataFrame.
    """
    clean_rows = []

    for row in rows:
        clean_row = row.copy()
        clean_row["best_params"] = json.dumps(clean_row["best_params"])
        clean_rows.append(clean_row)

    return pd.DataFrame(clean_rows)


def save_tuned_model(
    model: Any,
    model_name: str,
    models_dir: str | Path,
) -> Path:
    """Save a tuned model to disk.

    Args:
        model: Fitted model object.
        model_name: Model name.
        models_dir: Directory where models should be saved.

    Returns:
        Path to the saved model file.
    """
    output_dir = ensure_directory(models_dir)
    model_path = output_dir / f"{model_name}.joblib"

    joblib.dump(model, model_path)

    return model_path


def run_hyperparameter_tuning(
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Run hyperparameter tuning for configured candidate models.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing searches, best models, results, and paths.
    """
    config = load_config(config_path)
    tuning_config = config.get("tuning", {})

    scoring = str(tuning_config.get("scoring", "roc_auc"))
    cv = int(tuning_config.get("cv", 5))
    n_jobs = int(tuning_config.get("n_jobs", -1))
    random_state = int(tuning_config.get("random_state", 42))
    search_type = str(tuning_config.get("search_type", "randomized"))
    n_iter = int(tuning_config.get("n_iter", 25))

    output_dir = resolve_path(config, tuning_config.get("output_dir", "outputs/tuning"))
    models_dir = resolve_path(config, tuning_config.get("models_dir", "models/tuned"))

    ensure_directory(output_dir)
    ensure_directory(models_dir)

    splits = load_modeling_splits(config)

    X_train = splits["X_train"]
    y_train = splits["y_train"]
    X_val = splits["X_val"]
    y_val = splits["y_val"]

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a DataFrame.")
    if not isinstance(y_train, pd.Series):
        raise TypeError("y_train must be a Series.")
    if not isinstance(X_val, pd.DataFrame):
        raise TypeError("X_val must be a DataFrame.")
    if not isinstance(y_val, pd.Series):
        raise TypeError("y_val must be a Series.")

    candidate_models = build_tunable_models(config)
    model_names = get_tuning_model_names(config)

    searches = {}
    best_models = {}
    result_rows = []
    saved_model_paths = {}

    for model_name in model_names:
        model = candidate_models[model_name]
        param_grid = get_param_grid(config, model_name)

        search = run_model_search(
            model=model,
            param_grid=param_grid,
            X_train=X_train,
            y_train=y_train,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            random_state=random_state,
            search_type=search_type,
            n_iter=n_iter,
        )

        best_model = search.best_estimator_
        y_val_pred, y_val_proba = predict_labels_and_probabilities(best_model, X_val)

        validation_metrics = evaluate_classifier(
            y_true=y_val,
            y_pred=y_val_pred,
            y_proba=y_val_proba,
            model_name=model_name,
        )

        result_row = summarize_search_result(
            search=search,
            model_name=model_name,
            validation_metrics=validation_metrics,
        )

        model_path = save_tuned_model(best_model, model_name, models_dir)

        searches[model_name] = search
        best_models[model_name] = best_model
        result_rows.append(result_row)
        saved_model_paths[model_name] = str(model_path)

    results = search_results_to_dataframe(result_rows)
    results = results.sort_values(by=f"validation_{scoring}", ascending=False)

    results_path = output_dir / "tuning_validation_results.csv"
    paths_path = output_dir / "tuned_model_paths.json"

    results.to_csv(results_path, index=False)
    save_json(saved_model_paths, paths_path)

    return {
        "searches": searches,
        "best_models": best_models,
        "validation_results": results,
        "saved_model_paths": saved_model_paths,
        "results_path": str(results_path),
        "paths_path": str(paths_path),
    }
