from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from churn.analysis.interpretability import (
    _normalize_share,
    _select_positive_class_shap,
    combine_importance_methods,
    compute_permutation_importance,
    compute_shap_values,
    mean_abs_shap_importance,
    native_importance,
    run_interpretability_analysis,
    supported_shap_kind,
)


@pytest.fixture()
def classification_data() -> tuple[pd.DataFrame, pd.Series]:
    """Create a separable binary dataset with a clear dominant feature.

    Returns:
        Tuple of feature matrix and target vector.
    """
    rng = np.random.default_rng(7)
    n = 120
    strong = rng.normal(size=n)
    weak = rng.normal(size=n)
    noise = rng.normal(size=n)
    y = (strong + 0.3 * weak + rng.normal(scale=0.3, size=n) > 0).astype(int)

    X = pd.DataFrame({"strong": strong, "weak": weak, "noise": noise})

    return X, pd.Series(y, name="churn")


def test_supported_shap_kind_and_native(
    classification_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Test SHAP-kind detection and native importance extraction."""
    X, y = classification_data

    rf = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    logistic = LogisticRegression(max_iter=200).fit(X, y)
    mlp = MLPClassifier(hidden_layer_sizes=(8,), max_iter=80, random_state=0).fit(X, y)

    assert supported_shap_kind(rf) == "tree"
    assert supported_shap_kind(logistic) == "linear"
    assert supported_shap_kind(mlp) is None

    assert native_importance(rf, list(X.columns)) is not None
    assert (native_importance(logistic, list(X.columns)) >= 0).all()
    assert native_importance(mlp, list(X.columns)) is None


def test_compute_permutation_importance(
    classification_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Test permutation importance ranks the dominant feature on top."""
    X, y = classification_data
    model = RandomForestClassifier(n_estimators=40, random_state=0).fit(X, y)

    result = compute_permutation_importance(model, X, y, n_repeats=5, n_jobs=1)

    assert list(result.columns) == ["feature", "importance_mean", "importance_std"]
    assert len(result) == X.shape[1]
    assert result.iloc[0]["feature"] == "strong"


@pytest.mark.parametrize("model_kind", ["tree", "linear"])
def test_compute_shap_values_shapes(
    classification_data: tuple[pd.DataFrame, pd.Series],
    model_kind: str,
) -> None:
    """Test SHAP values are reduced to a 2D positive-class array."""
    pytest.importorskip("shap")
    X, y = classification_data

    if model_kind == "tree":
        model = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    else:
        model = LogisticRegression(max_iter=200).fit(X, y)

    shap_result = compute_shap_values(model, X, background=X, sample_size=40)
    values = np.asarray(shap_result["shap_values"])

    assert values.ndim == 2
    assert values.shape[1] == X.shape[1]
    assert values.shape[0] == 40

    importance = mean_abs_shap_importance(shap_result)
    assert list(importance.columns) == ["feature", "mean_abs_shap"]
    assert (importance["mean_abs_shap"] >= 0).all()


def test_select_positive_class_shap_picks_positive_class() -> None:
    """Test the positive class (index 1) is selected from every SHAP shape.

    This guards the invariant directly: for a binary classifier the two class
    slices are sign-flipped (class0 == -class1), so a shape-only test cannot
    detect picking the wrong class. Here the slices are deliberately distinct.
    """
    negative_class = np.array([[1.0, 2.0], [3.0, 4.0]])
    positive_class = np.array([[-1.0, -2.0], [-3.0, -4.0]])

    # List-of-arrays form (older binary SHAP output).
    from_list = _select_positive_class_shap([negative_class, positive_class])
    assert np.array_equal(from_list, positive_class)

    # 3-D (rows, features, classes) form.
    stacked = np.stack([negative_class, positive_class], axis=2)
    from_3d = _select_positive_class_shap(stacked)
    assert np.array_equal(from_3d, positive_class)

    # Plain 2-D form is returned unchanged.
    from_2d = _select_positive_class_shap(positive_class)
    assert np.array_equal(from_2d, positive_class)


def test_tree_shap_selects_positive_class_signed(
    classification_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Test that tree SHAP returns positive-class (not negative-class) values.

    The strong feature is positively associated with the label, so for the
    positive class its SHAP value must rise with the feature value (positive
    correlation). Selecting class 0 would flip the sign of that correlation, so
    this fails if the wrong class slice is chosen.
    """
    pytest.importorskip("shap")
    X, y = classification_data
    model = RandomForestClassifier(n_estimators=60, random_state=0).fit(X, y)

    # sample_size=None keeps every row in original order, so SHAP rows align
    # with X rows and can be correlated against the raw feature values.
    shap_result = compute_shap_values(model, X, sample_size=None)
    values = np.asarray(shap_result["shap_values"])
    strong_index = shap_result["feature_names"].index("strong")

    correlation = np.corrcoef(X["strong"].to_numpy(), values[:, strong_index])[0, 1]
    assert correlation > 0


def test_compute_shap_values_rejects_unsupported(
    classification_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Test that an unsupported model raises a clear error."""
    pytest.importorskip("shap")
    X, y = classification_data
    mlp = MLPClassifier(hidden_layer_sizes=(8,), max_iter=80, random_state=0).fit(X, y)

    with pytest.raises(ValueError):
        compute_shap_values(mlp, X)


def test_combine_importance_methods_normalization(
    classification_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Test combined importances are normalized to a share that sums to one."""
    X, y = classification_data
    model = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)

    native = native_importance(model, list(X.columns))
    perm = compute_permutation_importance(model, X, y, n_repeats=3, n_jobs=1)
    perm_series = perm.set_index("feature")["importance_mean"]

    combined = combine_importance_methods(
        "random_forest",
        {"native": native, "permutation": perm_series, "shap": None},
    )

    assert set(combined["method"].unique()) == {"native", "permutation"}
    for method in combined["method"].unique():
        share = combined[combined["method"] == method]["importance"].sum()
        assert share == pytest.approx(1.0, abs=1e-6)


def test_normalize_share_clips_negatives() -> None:
    """Test negative importances are clipped to zero before normalizing.

    Permutation importance can be slightly negative (noise); those features
    should contribute a zero share, and the remaining shares must still sum to
    one. A plain sum-normalization (no clipping) would assign them a negative
    share and distort the others, so this exercises the clip branch directly.
    """
    series = pd.Series({"a": 0.6, "b": -0.2, "c": 0.2})

    normalized = _normalize_share(series)

    assert normalized["b"] == 0.0
    assert normalized.sum() == pytest.approx(1.0, abs=1e-9)
    # a and c keep their relative magnitudes (0.6 : 0.2 -> 0.75 : 0.25).
    assert normalized["a"] == pytest.approx(0.75, abs=1e-9)
    assert normalized["c"] == pytest.approx(0.25, abs=1e-9)


def test_normalize_share_handles_all_nonpositive() -> None:
    """Test the divide-by-zero guard when nothing is positive."""
    series = pd.Series({"a": -0.1, "b": 0.0, "c": -0.5})

    normalized = _normalize_share(series)

    assert (normalized == 0.0).all()


@pytest.fixture()
def interpretability_config_file(
    tmp_path: Path,
    classification_data: tuple[pd.DataFrame, pd.Series],
) -> Path:
    """Create splits, tuned models, a manifest, and an interpretability config.

    Args:
        tmp_path: Temporary pytest path.
        classification_data: Small classification dataset.

    Returns:
        Path to the temporary config file.
    """
    X, y = classification_data

    train_dir = tmp_path / "data" / "processed" / "train"
    val_dir = tmp_path / "data" / "processed" / "val"
    test_dir = tmp_path / "data" / "processed" / "test"
    models_dir = tmp_path / "models" / "tuned"
    tuning_dir = tmp_path / "outputs" / "tuning"

    for directory in (train_dir, val_dir, test_dir, models_dir, tuning_dir):
        directory.mkdir(parents=True, exist_ok=True)

    X_train, y_train = X.iloc[:80], y.iloc[:80]
    X_val, y_val = X.iloc[80:], y.iloc[80:]

    X_train.to_csv(train_dir / "X_train.csv", index=False)
    y_train.to_frame(name="churn").to_csv(train_dir / "y_train.csv", index=False)
    X_val.to_csv(val_dir / "X_val.csv", index=False)
    y_val.to_frame(name="churn").to_csv(val_dir / "y_val.csv", index=False)
    X.iloc[80:].to_csv(test_dir / "X_test.csv", index=False)
    y.iloc[80:].to_frame(name="churn").to_csv(test_dir / "y_test.csv", index=False)

    # One tree model, one linear model, and one SHAP-unsupported model.
    rf = RandomForestClassifier(n_estimators=25, random_state=0).fit(X_train, y_train)
    logistic = LogisticRegression(max_iter=200).fit(X_train, y_train)
    mlp = MLPClassifier(hidden_layer_sizes=(8,), max_iter=100, random_state=0).fit(
        X_train, y_train
    )

    model_paths = {}
    for name, model in [
        ("random_forest", rf),
        ("logistic_regression", logistic),
        ("neural_network", mlp),
    ]:
        path = models_dir / f"{name}.joblib"
        joblib.dump(model, path)
        model_paths[name] = str(path)

    with (tuning_dir / "tuned_model_paths.json").open("w", encoding="utf-8") as file:
        json.dump(model_paths, file)

    config: dict[str, Any] = {
        "project": {"name": "test", "root": str(tmp_path)},
        "modeling_prep": {"split_output_dir": "data/processed"},
        "interpretability": {
            "output_dir": "outputs/interpretability",
            "tuned_paths_file": "outputs/tuning/tuned_model_paths.json",
            "eval_split": "val",
            "scoring": "roc_auc",
            "permutation": {"n_repeats": 3, "random_state": 42, "n_jobs": 1},
            "shap": {"sample_size": 30, "background_size": 20, "random_state": 42},
            "top_n_features": 10,
        },
    }

    config_dir = tmp_path / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "default.yaml"

    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file)

    return config_path


def test_run_interpretability_analysis(interpretability_config_file: Path) -> None:
    """Test the orchestrator produces tables and files for every model."""
    pytest.importorskip("shap")

    outputs = run_interpretability_analysis(interpretability_config_file)

    permutation_tables = outputs["permutation_tables"]
    assert set(permutation_tables.keys()) == {
        "random_forest",
        "logistic_regression",
        "neural_network",
    }

    # SHAP only for the tree and linear models.
    assert set(outputs["shap_importance_tables"].keys()) == {
        "random_forest",
        "logistic_regression",
    }

    comparison = outputs["comparison"]
    assert set(comparison["model"].unique()) == set(permutation_tables.keys())

    output_dir = Path(outputs["output_dir"])
    assert (output_dir / "feature_importance_methods_comparison.csv").exists()
    assert (output_dir / "interpretability_summary.json").exists()
    assert (output_dir / "permutation_importance_random_forest.csv").exists()
    assert (output_dir / "shap_mean_abs_logistic_regression.csv").exists()

    # The neural network is permutation-only.
    summary_models = outputs["summary"]["models"]
    assert summary_models["neural_network"]["shap_explainer"] is None
    assert summary_models["random_forest"]["shap_explainer"] == "tree"


def test_run_interpretability_requires_tuned_models(tmp_path: Path) -> None:
    """Test a clear error when the tuned-model manifest is missing."""
    train_dir = tmp_path / "data" / "processed" / "train"
    val_dir = tmp_path / "data" / "processed" / "val"
    test_dir = tmp_path / "data" / "processed" / "test"
    for directory in (train_dir, val_dir, test_dir):
        directory.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame({"a": [0.0, 1.0], "b": [1.0, 0.0]})
    target = pd.Series([0, 1], name="churn")
    for split_dir, split in [
        (train_dir, "train"),
        (val_dir, "val"),
        (test_dir, "test"),
    ]:
        frame.to_csv(split_dir / f"X_{split}.csv", index=False)
        target.to_frame().to_csv(split_dir / f"y_{split}.csv", index=False)

    config = {
        "project": {"name": "test", "root": str(tmp_path)},
        "modeling_prep": {"split_output_dir": "data/processed"},
        "interpretability": {
            "output_dir": "outputs/interpretability",
            "tuned_paths_file": "outputs/tuning/tuned_model_paths.json",
        },
    }

    config_dir = tmp_path / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "default.yaml"
    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file)

    with pytest.raises(FileNotFoundError):
        run_interpretability_analysis(config_path)
