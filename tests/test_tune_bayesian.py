from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from churn.config import load_config
from churn.modeling.tune import (
    build_dimension,
    get_bayes_space,
    run_hyperparameter_tuning,
)

pytest.importorskip("skopt")

from skopt.space import Categorical, Integer, Real  # noqa: E402


def test_build_dimension_real_integer_categorical() -> None:
    """Test that dimension specs map to the right scikit-optimize types."""
    real = build_dimension(
        {"type": "real", "low": 0.001, "high": 10.0, "prior": "log-uniform"}
    )
    integer = build_dimension({"type": "integer", "low": 2, "high": 8})
    categorical = build_dimension({"type": "categorical", "values": [None, "balanced"]})

    assert isinstance(real, Real)
    assert real.prior == "log-uniform"
    assert isinstance(integer, Integer)
    assert integer.low == 2 and integer.high == 8
    assert isinstance(categorical, Categorical)
    assert None in categorical.categories


def test_build_dimension_rejects_unknown_type() -> None:
    """Test that an unknown dimension type raises ValueError."""
    with pytest.raises(ValueError):
        build_dimension({"type": "quantum", "low": 0, "high": 1})


def test_get_bayes_space_from_default_config() -> None:
    """Test that the shipped config yields valid skopt search spaces."""
    config = load_config("configs/default.yaml")

    for model_name in [
        "logistic_regression",
        "random_forest",
        "xgboost",
        "neural_network",
    ]:
        space = get_bayes_space(config, model_name)

        assert space
        for dimension in space.values():
            assert isinstance(dimension, (Real | Integer | Categorical))


@pytest.fixture()
def bayesian_config_file(tmp_path: Path) -> Path:
    """Create a small dataset, splits, and a Bayesian tuning config.

    Args:
        tmp_path: Temporary pytest path.

    Returns:
        Path to the temporary config file.
    """
    rng = np.random.default_rng(0)
    n = 80
    feature_a = rng.normal(size=n)
    feature_b = rng.normal(size=n)
    feature_c = rng.normal(size=n)
    # A learnable signal so cross-validation produces meaningful scores.
    logits = 2.0 * feature_a - 1.5 * feature_b
    y = (logits + rng.normal(scale=0.5, size=n) > 0).astype(int)

    X = pd.DataFrame(
        {"feature_a": feature_a, "feature_b": feature_b, "feature_c": feature_c}
    )

    train_dir = tmp_path / "data" / "processed" / "train"
    val_dir = tmp_path / "data" / "processed" / "val"
    test_dir = tmp_path / "data" / "processed" / "test"

    for directory in (train_dir, val_dir, test_dir):
        directory.mkdir(parents=True, exist_ok=True)

    X.iloc[:50].to_csv(train_dir / "X_train.csv", index=False)
    pd.Series(y[:50], name="churn").to_frame().to_csv(
        train_dir / "y_train.csv", index=False
    )
    X.iloc[50:65].to_csv(val_dir / "X_val.csv", index=False)
    pd.Series(y[50:65], name="churn").to_frame().to_csv(
        val_dir / "y_val.csv", index=False
    )
    X.iloc[65:].to_csv(test_dir / "X_test.csv", index=False)
    pd.Series(y[65:], name="churn").to_frame().to_csv(
        test_dir / "y_test.csv", index=False
    )

    config: dict[str, Any] = {
        "project": {"name": "test", "root": str(tmp_path)},
        "modeling_prep": {"split_output_dir": "data/processed"},
        "modeling": {
            "random_forest": {"n_estimators": 20, "random_state": 42},
        },
        "tuning": {
            "output_dir": "outputs/tuning",
            "models_dir": "models/tuned",
            "scoring": "roc_auc",
            "cv": 2,
            "n_jobs": 1,
            "random_state": 42,
            "search_type": "bayesian",
            "bayes_n_iter": 4,
            "model_names": ["random_forest"],
            # Integer dimensions make best_params_ contain numpy integers, which
            # exercises the make_json_safe conversion in summarize_search_result;
            # the categorical with None covers the logistic-style value too.
            "bayes_spaces": {
                "random_forest": {
                    "n_estimators": {"type": "integer", "low": 10, "high": 40},
                    "max_depth": {"type": "integer", "low": 2, "high": 5},
                    "class_weight": {
                        "type": "categorical",
                        "values": [None, "balanced"],
                    },
                }
            },
        },
    }

    config_dir = tmp_path / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "default.yaml"

    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file)

    return config_path


def test_run_hyperparameter_tuning_bayesian(bayesian_config_file: Path) -> None:
    """Test the full Bayesian tuning path end to end on a small dataset."""
    outputs = run_hyperparameter_tuning(bayesian_config_file)

    results = outputs["validation_results"]

    assert not results.empty
    assert "random_forest" in results["model"].tolist()
    assert "validation_roc_auc" in results.columns

    # best_params must be JSON-serializable: skopt returns numpy scalars
    # (e.g. np.int64 for Integer dimensions) that plain json.dumps rejects, so
    # make_json_safe must convert them to native Python types. This assertion
    # fails if that conversion is bypassed.
    raw_params = results.loc[0, "best_params"]
    parsed = json.loads(raw_params)
    assert isinstance(parsed["n_estimators"], int)
    assert not isinstance(parsed["n_estimators"], bool)

    saved_path = Path(outputs["saved_model_paths"]["random_forest"])
    assert saved_path.exists()
