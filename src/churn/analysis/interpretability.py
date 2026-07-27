from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from churn.config import Config, load_config, resolve_path
from churn.modeling.train import load_modeling_splits
from churn.utils import ensure_directory, save_json

# Methods combined in the comparison tables, in display order.
IMPORTANCE_METHODS = ("native", "permutation", "shap")


def supported_shap_kind(model: Any) -> str | None:
    """Return the SHAP explainer family supported by a fitted model.

    Tree-based models (Random Forest, XGBoost) are explained with an exact
    tree explainer, and linear models (Logistic Regression) with a linear
    explainer. Other models (for example the MLP) return ``None`` and are
    covered by permutation importance instead.

    Args:
        model: Fitted estimator.

    Returns:
        ``"tree"``, ``"linear"``, or ``None`` if SHAP is not supported here.
    """
    if hasattr(model, "feature_importances_"):
        return "tree"

    if hasattr(model, "coef_"):
        return "linear"

    return None


def native_importance(model: Any, feature_names: list[str]) -> pd.Series | None:
    """Return a model's built-in feature importance as non-negative magnitudes.

    Tree models expose ``feature_importances_`` directly. Linear models expose
    signed coefficients, which are converted to absolute magnitudes so they can
    be compared against the other (non-negative) importance methods.

    Args:
        model: Fitted estimator.
        feature_names: Feature names in model input order.

    Returns:
        Importance series indexed by feature name, or ``None`` when the model
        exposes neither importances nor coefficients.
    """
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
        return pd.Series(values, index=feature_names, name="importance")

    if hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
        return pd.Series(values, index=feature_names, name="importance")

    return None


def compute_permutation_importance(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    scoring: str = "roc_auc",
    n_repeats: int = 10,
    random_state: int = 42,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Compute permutation feature importance for a fitted model.

    Permutation importance measures the drop in a scoring metric when a single
    feature's values are randomly shuffled, so it is model agnostic and works
    for every estimator that produces probabilities.

    Args:
        model: Fitted estimator.
        X: Feature matrix to evaluate on (held-out data is recommended).
        y: True target values aligned with ``X``.
        scoring: Scikit-learn scoring metric used to measure the score drop.
        n_repeats: Number of shuffles per feature.
        random_state: Random seed controlling the shuffles.
        n_jobs: Number of parallel jobs.

    Returns:
        DataFrame with ``feature``, ``importance_mean``, and ``importance_std``
        columns, sorted by mean importance descending.
    """
    result = permutation_importance(
        model,
        X,
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    frame = pd.DataFrame(
        {
            "feature": list(X.columns),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )

    return frame.sort_values(
        by="importance_mean",
        ascending=False,
    ).reset_index(drop=True)


def _select_positive_class_shap(raw_values: Any) -> np.ndarray:
    """Reduce raw SHAP output to a 2D positive-class array.

    SHAP returns different shapes across estimator types and versions: a list
    of per-class arrays, a 3D ``(rows, features, classes)`` array, or a plain
    2D ``(rows, features)`` array. This normalizes all of them to the
    positive-class contributions with shape ``(rows, features)``.

    Args:
        raw_values: Raw output of a SHAP explainer.

    Returns:
        2D array of positive-class SHAP values.
    """
    if isinstance(raw_values, list):
        index = 1 if len(raw_values) > 1 else 0
        return np.asarray(raw_values[index], dtype=float)

    array = np.asarray(raw_values, dtype=float)

    if array.ndim == 3:
        class_index = 1 if array.shape[2] > 1 else 0
        return array[:, :, class_index]

    return array


def compute_shap_values(
    model: Any,
    X: pd.DataFrame,
    background: pd.DataFrame | None = None,
    sample_size: int | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute positive-class SHAP values for a tree or linear model.

    Args:
        model: Fitted tree-based or linear estimator.
        X: Feature matrix to explain.
        background: Background data for the linear masker. Defaults to the
            sampled rows when not provided.
        sample_size: Optional cap on the number of rows explained. Sampling
            keeps tree and (especially) linear explanations fast.
        random_state: Random seed controlling the row sample.

    Returns:
        Dictionary with ``shap_values`` (2D array), ``X_sample`` (the explained
        rows), ``feature_names``, and ``explainer_kind``.

    Raises:
        ValueError: If the model is not supported by the tree/linear explainers.
    """
    import shap

    kind = supported_shap_kind(model)

    if kind is None:
        raise ValueError(
            "compute_shap_values supports tree and linear models only; "
            "use permutation importance for other estimators."
        )

    X_sample = X

    if sample_size is not None and len(X) > sample_size:
        X_sample = X.sample(n=sample_size, random_state=random_state)

    if kind == "tree":
        explainer = shap.TreeExplainer(model)
        raw_values = explainer.shap_values(X_sample, check_additivity=False)
    else:
        background_data = background if background is not None else X_sample
        explainer = shap.LinearExplainer(model, background_data)
        raw_values = explainer.shap_values(X_sample)

    shap_values = _select_positive_class_shap(raw_values)

    return {
        "shap_values": shap_values,
        "X_sample": X_sample,
        "feature_names": list(X.columns),
        "explainer_kind": kind,
    }


def mean_abs_shap_importance(shap_result: dict[str, Any]) -> pd.DataFrame:
    """Summarize SHAP values as mean absolute contribution per feature.

    Args:
        shap_result: Output of :func:`compute_shap_values`.

    Returns:
        DataFrame with ``feature`` and ``mean_abs_shap`` columns, sorted by
        mean absolute SHAP value descending.
    """
    values = np.asarray(shap_result["shap_values"], dtype=float)
    mean_abs = np.abs(values).mean(axis=0)

    frame = pd.DataFrame(
        {
            "feature": shap_result["feature_names"],
            "mean_abs_shap": mean_abs,
        }
    )

    return frame.sort_values(
        by="mean_abs_shap",
        ascending=False,
    ).reset_index(drop=True)


def _normalize_share(series: pd.Series) -> pd.Series:
    """Convert importances to a non-negative share that sums to one.

    Negative permutation-importance values (noise) are clipped to zero so the
    share stays interpretable across methods.

    Args:
        series: Raw importance series indexed by feature.

    Returns:
        Normalized importance share indexed by feature.
    """
    clipped = series.clip(lower=0)
    total = float(clipped.sum())

    if total == 0.0:
        return clipped

    return clipped / total


def combine_importance_methods(
    model_name: str,
    method_importances: dict[str, pd.Series],
) -> pd.DataFrame:
    """Combine importance methods for one model into a tidy comparison table.

    Each method's importances are normalized to a share that sums to one so
    that magnitudes from different methods (native importances, permutation
    score drops, mean absolute SHAP) are comparable on a single axis.

    Args:
        model_name: Name of the model.
        method_importances: Mapping from method name to importance series
            indexed by feature.

    Returns:
        Long DataFrame with ``feature``, ``importance``, ``method``, and
        ``model`` columns.
    """
    frames = []

    for method, series in method_importances.items():
        if series is None:
            continue

        normalized = _normalize_share(series)

        frame = pd.DataFrame(
            {
                "feature": normalized.index,
                "importance": normalized.to_numpy(),
            }
        )
        frame["method"] = method
        frame["model"] = model_name
        frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=["feature", "importance", "method", "model"])

    return pd.concat(frames, ignore_index=True)


def load_tuned_models(config: Config) -> dict[str, Any]:
    """Load tuned models saved by the hyperparameter-tuning step.

    Args:
        config: Project configuration dictionary.

    Returns:
        Mapping from model name to fitted estimator.

    Raises:
        FileNotFoundError: If the tuned-model path manifest is missing.
    """
    interpret_config = config.get("interpretability", {})
    paths_file = resolve_path(
        config,
        interpret_config.get(
            "tuned_paths_file", "outputs/tuning/tuned_model_paths.json"
        ),
    )

    if not Path(paths_file).exists():
        raise FileNotFoundError(
            f"Tuned model manifest not found at {paths_file}. "
            "Run `churn tune` before `churn interpret`."
        )

    import json

    with Path(paths_file).open("r", encoding="utf-8") as file:
        model_paths = json.load(file)

    models = {}

    for model_name, model_path in model_paths.items():
        resolved = resolve_path(config, model_path)
        models[model_name] = joblib.load(resolved)

    return models


def run_interpretability_analysis(
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Run permutation-importance and SHAP analysis for the tuned models.

    The tuned models produced by the hyperparameter-tuning step are loaded and
    explained on a held-out split. For every model permutation importance is
    computed; tree and linear models additionally receive SHAP explanations.
    All per-model and combined tables are written under the configured
    interpretability output directory so they can be reused by notebooks and
    reports.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary with per-model permutation tables, SHAP results, the
        combined comparison table, and the saved-output paths.
    """
    config = load_config(config_path)
    interpret_config = config.get("interpretability", {})

    output_dir = resolve_path(
        config,
        interpret_config.get("output_dir", "outputs/interpretability"),
    )
    ensure_directory(output_dir)

    scoring = str(interpret_config.get("scoring", "roc_auc"))
    eval_split = str(interpret_config.get("eval_split", "val"))
    top_n_features = int(interpret_config.get("top_n_features", 20))

    permutation_config = interpret_config.get("permutation", {})
    n_repeats = int(permutation_config.get("n_repeats", 10))
    permutation_random_state = int(permutation_config.get("random_state", 42))
    permutation_n_jobs = int(permutation_config.get("n_jobs", -1))

    shap_config = interpret_config.get("shap", {})
    shap_sample_size = int(shap_config.get("sample_size", 400))
    shap_background_size = int(shap_config.get("background_size", 200))
    shap_random_state = int(shap_config.get("random_state", 42))

    splits = load_modeling_splits(config)
    X_eval = splits[f"X_{eval_split}"]
    y_eval = splits[f"y_{eval_split}"]

    if not isinstance(X_eval, pd.DataFrame):
        raise TypeError("Evaluation features must be a DataFrame.")
    if not isinstance(y_eval, pd.Series):
        raise TypeError("Evaluation target must be a Series.")

    feature_names = X_eval.columns.tolist()
    background = X_eval.sample(
        n=min(shap_background_size, len(X_eval)),
        random_state=shap_random_state,
    )

    models = load_tuned_models(config)

    permutation_tables: dict[str, pd.DataFrame] = {}
    shap_results: dict[str, dict[str, Any]] = {}
    shap_importance_tables: dict[str, pd.DataFrame] = {}
    comparison_frames = []
    summary_models: dict[str, Any] = {}

    for model_name, model in models.items():
        permutation_df = compute_permutation_importance(
            model=model,
            X=X_eval,
            y=y_eval,
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=permutation_random_state,
            n_jobs=permutation_n_jobs,
        )
        permutation_tables[model_name] = permutation_df
        permutation_df.to_csv(
            output_dir / f"permutation_importance_{model_name}.csv",
            index=False,
        )

        permutation_series = permutation_df.set_index("feature")["importance_mean"]
        native_series = native_importance(model, feature_names)

        shap_series = None
        shap_kind = supported_shap_kind(model)

        if shap_kind is not None:
            shap_result = compute_shap_values(
                model=model,
                X=X_eval,
                background=background,
                sample_size=shap_sample_size,
                random_state=shap_random_state,
            )
            shap_results[model_name] = shap_result

            shap_importance_df = mean_abs_shap_importance(shap_result)
            shap_importance_tables[model_name] = shap_importance_df
            shap_importance_df.to_csv(
                output_dir / f"shap_mean_abs_{model_name}.csv",
                index=False,
            )

            shap_series = shap_importance_df.set_index("feature")["mean_abs_shap"]

        method_importances = {
            "native": native_series,
            "permutation": permutation_series,
            "shap": shap_series,
        }

        comparison = combine_importance_methods(model_name, method_importances)
        comparison_frames.append(comparison)

        summary_models[model_name] = {
            "shap_explainer": shap_kind,
            "top_permutation_features": permutation_df.head(5)["feature"].tolist(),
        }

    comparison_df = (
        pd.concat(comparison_frames, ignore_index=True)
        if comparison_frames
        else pd.DataFrame(columns=["feature", "importance", "method", "model"])
    )

    comparison_path = output_dir / "feature_importance_methods_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    summary = {
        "eval_split": eval_split,
        "n_eval_rows": int(len(X_eval)),
        "scoring": scoring,
        "permutation": {
            "n_repeats": n_repeats,
            "random_state": permutation_random_state,
        },
        "shap": {
            "sample_size": shap_sample_size,
            "background_size": shap_background_size,
        },
        "models": summary_models,
        "top_n_features": top_n_features,
    }

    summary_path = output_dir / "interpretability_summary.json"
    save_json(summary, summary_path)

    return {
        "permutation_tables": permutation_tables,
        "shap_results": shap_results,
        "shap_importance_tables": shap_importance_tables,
        "comparison": comparison_df,
        "summary": summary,
        "output_dir": str(output_dir),
        "comparison_path": str(comparison_path),
        "summary_path": str(summary_path),
    }
