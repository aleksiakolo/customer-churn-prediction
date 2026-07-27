# Customer Churn — Bayesian Search & Interpretability Change Report

**Date:** 2026-06-26
**Scope:** Customer Churn modeling project
**Author:** Aleksia Kolo (with Claude Code)

This report documents the changes made to fulfill the Customer Churn items from
the weekly plan:

> 1. Add Bayesian hyperparameter optimization (scikit-optimize) to improve over the previous grid/randomized search workflow.
> 2. Add SHAP-based explanations to analyze model feature contributions.
> 3. Add permutation importance analysis to compare model behavior across features.
> 4. Connect the interpretability outputs to the existing evaluation and visualization workflows.
> 5. Update modeling/report components to reflect the new Bayesian search and interpretability additions.

Everything below was implemented, wired into the CLI/config/notebooks, covered
by tests, and **executed end-to-end on the real Telco churn data** so the saved
outputs reflect actual results (not placeholders).

---

## 1. Summary of what changed

| Area | Change | Why |
| --- | --- | --- |
| Hyperparameter tuning | Added a `bayesian` search type backed by scikit-optimize `BayesSearchCV`, with per-model search spaces in config. Made it the default. | Bayesian optimization models the score/hyperparameter relationship and proposes promising configurations, so it is more sample-efficient than randomized/grid search. |
| Interpretability (new module) | Added `src/churn/analysis/interpretability.py` with permutation importance, SHAP (tree + linear), and a method-comparison combiner. | Explain *why* the models predict churn, not just how well they score. |
| Plots | Added `plot_permutation_importance`, `plot_shap_bar`, and `plot_importance_method_comparison` to `analysis/plots.py`. | Connect interpretability to the existing visualization layer. |
| CLI | Added `churn interpret`; added interpretability to `churn all`. | Make the new analysis reproducible from one command. |
| Notebook | Added `notebooks/11_interpretability_and_bayesian_search.ipynb` (executed, with rendered figures). | Visual walkthrough of the Bayesian results and the SHAP / permutation explanations. |
| Tests | Added `tests/test_tune_bayesian.py` and `tests/test_interpretability.py` (16 tests). | Lock in the new behavior; full suite now 65 passing. |
| Config | Added `tuning.bayes_spaces`, `tuning.bayes_n_iter`, and an `interpretability` section to `configs/default.yaml`. | Keep the workflow config-driven and reproducible. |
| Dependencies | Added `scikit-optimize` and `shap` (+ transitive) to `requirements.txt` and `pyproject.toml`. | Required by the new code. |
| Docs | Updated `README.md` (CLI, tuning section, new step 9, outputs, notebooks table, modules) and `Makefile` (`tune`, `interpret` targets). | Reflect the new workflow. |

---

## 2. Bayesian hyperparameter optimization

### What
A third optimizer, `search_type: bayesian`, was added alongside the existing
`grid` and `randomized` paths and made the default. It uses scikit-optimize's
`BayesSearchCV` (Gaussian-process surrogate) to choose which hyperparameter
configuration to evaluate next, instead of sampling blindly.

### How
- `src/churn/modeling/tune.py`
  - `build_dimension(spec)` converts a YAML dimension spec into a scikit-optimize
    `Real` / `Integer` / `Categorical` dimension (with optional `log-uniform`
    prior for scale parameters).
  - `get_bayes_space(config, model_name)` builds a model's full search space.
  - `run_model_search(...)` gained a `bayesian` branch that constructs
    `BayesSearchCV`.
  - `run_hyperparameter_tuning(...)` selects `bayes_spaces` vs `param_grids` based
    on `search_type` and uses `bayes_n_iter` (default 32) for the Bayesian budget.
  - `summarize_search_result(...)` now passes `best_params_` through
    `make_json_safe(...)` because scikit-optimize returns NumPy scalars
    (`np.int64`/`np.float64`) that the previous `json.dumps` could not serialize.
- `configs/default.yaml` — added `tuning.bayes_spaces` for all four models with
  log-uniform priors on `C`, `learning_rate`, `alpha`, `learning_rate_init`,
  `reg_alpha`, and `reg_lambda`. The `param_grids` are kept so `randomized`/`grid`
  still work.

### Why
The previous randomized search sampled 40 configurations per model with no
learning between samples. Bayesian optimization reaches comparable or better
cross-validated scores with **fewer evaluations (32)** by concentrating its
budget on promising regions.

### Design note
The MLP's `hidden_layer_sizes` is **not** a Bayesian dimension. scikit-optimize
cannot treat a variable-length layer tuple as a single search dimension
(`Categorical` of differently-shaped tuples raises an error), so the architecture
is held at the value configured under `modeling.mlp`, and the network's
regularization/optimization hyperparameters (`alpha`, `learning_rate_init`,
`batch_size`) are tuned instead. Architecture choice remains available through
the `randomized`/`grid` paths.

### Results (real run, `cv=5`, `scoring=roc_auc`)

The previous randomized results were preserved as
`outputs/tuning/baseline_randomized_validation_results.csv`. Bayesian results are
in `outputs/tuning/tuning_validation_results.csv`.

| Model | CV ROC-AUC (randomized, 40 iters) | CV ROC-AUC (Bayesian, 32 iters) | Δ CV | Val ROC-AUC (randomized) | Val ROC-AUC (Bayesian) | Δ Val |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| xgboost | 0.84993 | **0.85056** | +0.00063 | 0.83712 | **0.83909** | +0.00196 |
| random_forest | 0.84836 | **0.84850** | +0.00014 | 0.83509 | **0.83697** | +0.00188 |
| neural_network | 0.84755 | 0.84661 | −0.00094 | 0.83251 | **0.83389** | +0.00138 |
| logistic_regression | 0.84784 | 0.84784 | 0.00000 | 0.83242 | 0.83242 | 0.00000 |

**Takeaways (honest):**
- On **validation** ROC-AUC, every model is equal or better under Bayesian search,
  with fewer evaluations.
- On **cross-validation**, XGBoost and Random Forest improve, Logistic Regression
  is identical (it re-found `C=10`), and the Neural Network is marginally lower
  (−0.0009) because its architecture is fixed under Bayesian search; its
  validation score still improved.
- XGBoost remains the strongest single model (val ROC-AUC **0.839**).

---

## 3. SHAP feature contributions

### What
SHAP values quantify how much each feature pushes an individual prediction toward
or away from churn, and (aggregated) which features matter most overall.

### How — `src/churn/analysis/interpretability.py`
- `supported_shap_kind(model)` → `"tree"` for Random Forest / XGBoost,
  `"linear"` for Logistic Regression, `None` otherwise.
- `compute_shap_values(...)` uses `shap.TreeExplainer` (exact for tree models) or
  `shap.LinearExplainer` (linear models), samples up to `shap.sample_size` rows,
  and normalizes the raw output to a 2-D positive-class array via
  `_select_positive_class_shap(...)` (handles list / 3-D / 2-D SHAP shapes across
  versions).
- `mean_abs_shap_importance(...)` reduces SHAP values to mean |SHAP| per feature.

### Why
SHAP is the most trusted local + global explanation method for tabular models and
gives direction (does fiber-optic internet raise or lower churn?), which native
importances do not. The MLP is intentionally **not** SHAP-explained here (kernel
SHAP on a neural net is slow and noisy); it is covered by permutation importance.

---

## 4. Permutation importance

### What
Permutation importance measures the drop in validation ROC-AUC when a single
feature's values are shuffled — a model-agnostic global importance that works for
**every** tuned model, including the MLP.

### How
`compute_permutation_importance(model, X, y, scoring, n_repeats, ...)` wraps
scikit-learn's `permutation_importance` and returns a sorted table of
`importance_mean` ± `importance_std`. It is computed on the held-out validation
split so it reflects generalization, not training fit.

### Why
It provides a common importance axis across all model families and a sanity check
against SHAP and the models' built-in importances.

---

## 5. Connecting interpretability to the existing workflow

- **Combiner:** `combine_importance_methods(...)` normalizes native importance,
  permutation importance, and mean |SHAP| each to a share summing to one, so the
  three views are directly comparable. Output:
  `outputs/interpretability/feature_importance_methods_comparison.csv`.
- **Visualization layer:** new plotting functions live in the same
  `analysis/plots.py` used by the rest of the project
  (`plot_permutation_importance`, `plot_shap_bar`,
  `plot_importance_method_comparison`).
- **Orchestrator + CLI:** `run_interpretability_analysis(config_path)` loads the
  tuned models from the tuning manifest, explains them on the validation split,
  and writes all tables + a JSON summary. Exposed as `churn interpret` and added
  to `churn all`.
- **Notebook:** `notebooks/11_interpretability_and_bayesian_search.ipynb` renders
  the Bayesian-vs-randomized comparison, permutation importance, the SHAP bar +
  beeswarm, and the method comparison.

### Cross-method agreement (real run, validation split, n=1198)

The three methods agree on the dominant churn drivers, which strengthens
confidence in the explanations:

- **XGBoost — permutation top 5:** `contract`, `tenure_scaled`,
  `internet_service_fiber_optic`, `monthly_charges_scaled`,
  `payment_method_electronic_check`.
- **XGBoost — mean |SHAP| top 5:** `contract`, `tenure_scaled`,
  `internet_service_fiber_optic`, `monthly_charges_scaled`, `internet_service_no`.
- **Logistic Regression — permutation top 5:** `tenure_scaled`,
  `internet_service_fiber_optic`, `monthly_charges_scaled`, `internet_service_no`,
  `contract`.

These match the project's previously documented churn drivers (contract type,
tenure, charges, internet service, payment method).

---

## 6. How to reproduce

```bash
# from the repo root, with the project venv active
churn tune       --config configs/default.yaml   # Bayesian search (default)
churn interpret  --config configs/default.yaml   # SHAP + permutation importance
# or run the whole pipeline:
churn all        --config configs/default.yaml
```

> Note: if the `churn` console script is not on the path in your environment, use
> `PYTHONPATH=src python -m churn.cli <command>` (the editable console-script entry
> was already broken before these changes).

Notebook: open `notebooks/11_interpretability_and_bayesian_search.ipynb`.

---

## 7. Tests

- `tests/test_tune_bayesian.py` — dimension building, search-space construction
  from the shipped config, and a full Bayesian tuning run on a small dataset
  (including JSON-safety of `best_params`).
- `tests/test_interpretability.py` — SHAP-kind detection, native importance,
  permutation importance ranking, SHAP value shapes (tree + linear), the
  normalization invariant, the end-to-end orchestrator, and the
  missing-tuned-models error path.

Full suite: **65 passed** (`PYTHONPATH=src pytest`). New/changed source files pass
`ruff check`. The tests were hardened after an adversarial review so that each
guards the invariant it claims (positive-class SHAP selection, the
negative-clipping branch of share normalization, and the numpy→native
`make_json_safe` conversion all fail the suite if regressed).

---

## 8. Dependencies added

`scikit-optimize==0.10.2`, `shap==0.52.0`, and their transitive packages
(`numba`, `llvmlite`, `slicer`, `cloudpickle`, `pyaml`) were added to
`requirements.txt`; `scikit-optimize>=0.10.2` and `shap>=0.46` were added to
`pyproject.toml`.

---

## 9. Files changed / added

**Added**
- `src/churn/analysis/interpretability.py`
- `tests/test_tune_bayesian.py`
- `tests/test_interpretability.py`
- `notebooks/11_interpretability_and_bayesian_search.ipynb`
- `reports/customer_churn_interpretability_and_bayesian_search.md` (this file)
- `outputs/interpretability/*` and `outputs/tuning/baseline_randomized_validation_results.csv`

**Modified**
- `src/churn/modeling/tune.py` (Bayesian search)
- `src/churn/analysis/plots.py` (interpretability plots)
- `src/churn/cli.py` (`interpret` command)
- `configs/default.yaml` (`bayes_spaces`, `bayes_n_iter`, `interpretability`)
- `requirements.txt`, `pyproject.toml`, `README.md`, `Makefile`
- `outputs/tuning/tuning_validation_results.csv`, `models/tuned/*.joblib` (regenerated by the Bayesian run)
