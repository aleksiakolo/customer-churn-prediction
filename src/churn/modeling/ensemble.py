from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression

from churn.analysis.diagnostics import find_best_threshold, threshold_metrics_table
from churn.analysis.metrics import evaluate_classifier
from churn.config import load_config, resolve_path
from churn.modeling.train import load_modeling_splits, predict_labels_and_probabilities
from churn.modeling.tune import run_hyperparameter_tuning
from churn.utils import ensure_directory, save_json


def select_top_models(
    validation_results: pd.DataFrame,
    metric: str = "validation_roc_auc",
    top_n: int = 3,
) -> list[str]:
    """Select top-performing model names from validation results.

    Args:
        validation_results: Tuning validation results table.
        metric: Metric column used for ranking.
        top_n: Number of models to select.

    Returns:
        List of selected model names.
    """
    ranked = validation_results.sort_values(by=metric, ascending=False)

    return ranked["model"].head(top_n).tolist()


def make_named_estimators(
    models: dict[str, Any], model_names: list[str]
) -> list[tuple[str, Any]]:
    """Create sklearn-compatible named estimator tuples.

    Args:
        models: Dictionary mapping model names to fitted or unfitted estimators.
        model_names: Model names to include.

    Returns:
        List of named estimator tuples.
    """
    estimators = []

    for model_name in model_names:
        estimators.append((model_name, models[model_name]))

    return estimators


def metric_weights(
    validation_results: pd.DataFrame,
    model_names: list[str],
    metric: str = "validation_roc_auc",
) -> dict[str, float]:
    """Create ensemble weights from validation metric values.

    Args:
        validation_results: Validation results table.
        model_names: Model names to weight.
        metric: Metric column used for weighting.

    Returns:
        Dictionary mapping model names to normalized weights.
    """
    filtered = validation_results[validation_results["model"].isin(model_names)]
    scores = filtered.set_index("model")[metric].astype(float)

    min_score = scores.min()
    adjusted_scores = scores - min_score + 1e-6
    total = adjusted_scores.sum()

    weights = {}

    for model_name, score in adjusted_scores.items():
        weights[model_name] = float(score / total)

    return weights


def weighted_average_probabilities(
    probabilities: dict[str, pd.Series],
    weights: dict[str, float],
) -> pd.Series:
    """Average predicted probabilities using model weights.

    Args:
        probabilities: Mapping from model names to probability series.
        weights: Mapping from model names to weights.

    Returns:
        Weighted average probability series.
    """
    weighted_sum = None

    for model_name, proba in probabilities.items():
        weight = weights[model_name]

        if weighted_sum is None:
            weighted_sum = proba.astype(float) * weight
        else:
            weighted_sum = weighted_sum + proba.astype(float) * weight

    if weighted_sum is None:
        raise ValueError("No probabilities were provided.")

    weighted_sum.name = "weighted_average_probability"

    return weighted_sum


def build_soft_voting_ensemble(
    models: dict[str, Any],
    model_names: list[str],
    weights: dict[str, float] | None = None,
) -> VotingClassifier:
    """Build a soft-voting ensemble.

    Args:
        models: Dictionary mapping model names to estimators.
        model_names: Model names to include in the ensemble.
        weights: Optional model weights.

    Returns:
        Soft-voting classifier.
    """
    estimators = make_named_estimators(models, model_names)

    ordered_weights = None

    if weights is not None:
        ordered_weights = [weights[model_name] for model_name in model_names]

    return VotingClassifier(
        estimators=estimators,
        voting="soft",
        weights=ordered_weights,
    )


def build_stacking_ensemble(
    models: dict[str, Any],
    model_names: list[str],
    cv: int = 5,
) -> StackingClassifier:
    """Build a stacking classifier.

    Args:
        models: Dictionary mapping model names to estimators.
        model_names: Model names to include as base estimators.
        cv: Cross-validation folds for stacking.

    Returns:
        Stacking classifier.
    """
    estimators = make_named_estimators(models, model_names)

    final_estimator = LogisticRegression(max_iter=1000)

    return StackingClassifier(
        estimators=estimators,
        final_estimator=final_estimator,
        stack_method="predict_proba",
        cv=cv,
        n_jobs=-1,
    )


def evaluate_probability_ensemble(
    y_true: pd.Series,
    y_proba: pd.Series,
    model_name: str,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate probability-based ensemble outputs.

    Args:
        y_true: True target values.
        y_proba: Predicted positive-class probabilities.
        model_name: Name of the ensemble.
        threshold: Classification threshold.

    Returns:
        Evaluation metrics dictionary.
    """
    y_pred = (y_proba >= threshold).astype(int)

    return evaluate_classifier(
        y_true=y_true,
        y_pred=y_pred,
        y_proba=y_proba,
        model_name=model_name,
    )


def save_ensemble_model(
    model: Any,
    model_name: str,
    models_dir: str | Path,
) -> Path:
    """Save an ensemble model.

    Args:
        model: Fitted model object.
        model_name: Name of the model.
        models_dir: Directory where the model should be saved.

    Returns:
        Path to the saved model.
    """
    output_dir = ensure_directory(models_dir)
    path = output_dir / f"{model_name}.joblib"

    joblib.dump(model, path)

    return path


def run_ensemble_modeling(
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Run tuning, top-model selection, and ensemble modeling.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing ensemble outputs.
    """
    config = load_config(config_path)
    ensemble_config = config.get("ensemble", {})

    tuning_outputs = run_hyperparameter_tuning(config_path)
    best_models = tuning_outputs["best_models"]
    validation_results = tuning_outputs["validation_results"]

    selection_metric = str(ensemble_config.get("selection_metric", "roc_auc"))
    selection_metric_column = f"validation_{selection_metric}"
    top_n = int(ensemble_config.get("top_n_models", 3))

    selected_model_names = select_top_models(
        validation_results=validation_results,
        metric=selection_metric_column,
        top_n=top_n,
    )

    weights = metric_weights(
        validation_results=validation_results,
        model_names=selected_model_names,
        metric=selection_metric_column,
    )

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

    model_probabilities = {}

    for model_name in selected_model_names:
        _, proba = predict_labels_and_probabilities(best_models[model_name], X_val)
        model_probabilities[model_name] = proba

    weighted_proba = weighted_average_probabilities(
        probabilities=model_probabilities,
        weights=weights,
    )

    threshold_table = threshold_metrics_table(
        y_true=y_val,
        y_proba=weighted_proba,
        threshold_min=float(ensemble_config.get("threshold_min", 0.10)),
        threshold_max=float(ensemble_config.get("threshold_max", 0.90)),
        threshold_step=float(ensemble_config.get("threshold_step", 0.01)),
    )

    threshold_metric = str(ensemble_config.get("threshold_metric", "f1"))
    best_threshold = find_best_threshold(
        threshold_table=threshold_table,
        metric=threshold_metric,
    )

    weighted_metrics = evaluate_probability_ensemble(
        y_true=y_val,
        y_proba=weighted_proba,
        model_name="weighted_probability_ensemble",
        threshold=best_threshold["threshold"],
    )

    soft_voting = build_soft_voting_ensemble(
        models=best_models,
        model_names=selected_model_names,
        weights=weights,
    )
    soft_voting.fit(X_train, y_train)

    soft_pred, soft_proba = predict_labels_and_probabilities(soft_voting, X_val)
    soft_metrics = evaluate_classifier(
        y_true=y_val,
        y_pred=soft_pred,
        y_proba=soft_proba,
        model_name="soft_voting_ensemble",
    )

    stacking_cv = int(ensemble_config.get("stacking", {}).get("cv", 5))

    stacking = build_stacking_ensemble(
        models=best_models,
        model_names=selected_model_names,
        cv=stacking_cv,
    )
    stacking.fit(X_train, y_train)

    stacking_pred, stacking_proba = predict_labels_and_probabilities(stacking, X_val)
    stacking_metrics = evaluate_classifier(
        y_true=y_val,
        y_pred=stacking_pred,
        y_proba=stacking_proba,
        model_name="stacking_ensemble",
    )

    ensemble_results = pd.DataFrame(
        [
            weighted_metrics,
            soft_metrics,
            stacking_metrics,
        ]
    )

    output_dir = resolve_path(
        config,
        ensemble_config.get("output_dir", "outputs/ensemble"),
    )
    models_dir = resolve_path(
        config,
        ensemble_config.get("models_dir", "models/ensemble"),
    )

    ensure_directory(output_dir)
    ensure_directory(models_dir)

    ensemble_results.to_csv(output_dir / "ensemble_validation_results.csv", index=False)
    threshold_table.to_csv(output_dir / "weighted_threshold_metrics.csv", index=False)

    save_json(weights, output_dir / "ensemble_weights.json")
    save_json(best_threshold, output_dir / "weighted_best_threshold.json")

    soft_path = save_ensemble_model(soft_voting, "soft_voting_ensemble", models_dir)
    stacking_path = save_ensemble_model(stacking, "stacking_ensemble", models_dir)

    return {
        "selected_model_names": selected_model_names,
        "weights": weights,
        "best_threshold": best_threshold,
        "threshold_table": threshold_table,
        "ensemble_results": ensemble_results,
        "soft_voting_model": soft_voting,
        "stacking_model": stacking,
        "weighted_proba": weighted_proba,
        "soft_proba": soft_proba,
        "stacking_proba": stacking_proba,
        "soft_model_path": str(soft_path),
        "stacking_model_path": str(stacking_path),
    }
