# Customer Churn Prediction

A reproducible machine learning pipeline for customer churn prediction using the Telco customer churn dataset.

This project started as a notebook-based churn analysis and was refactored into a modular, source-code-backed workflow. The final project includes data auditing, cleaning, preprocessing, EDA, train/validation/test splitting, baseline modeling, advanced models, hyperparameter tuning, ensemble modeling, threshold optimization, diagnostics, CLI commands, tests, Docker support, and report-ready outputs.

Repository: https://github.com/aleksiakolo/customer-churn-prediction

---

## Project Overview

Customer churn prediction is a binary classification problem. The goal is to predict whether a customer is likely to churn based on demographic, account, service, and billing information.

The final target column is:

```text
churn
````

where:

```text
0 = customer did not churn
1 = customer churned
```

The project focuses not only on model accuracy, but also on precision, recall, F1 score, ROC-AUC, threshold selection, and error diagnostics. This is important because churn data is imbalanced and the cost of false negatives and false positives may differ depending on the business use case.

---

## Main Goals

The project is designed to:

1. Clean and standardize the raw customer churn dataset.
2. Convert notebook logic into reusable source code.
3. Build a reproducible preprocessing and modeling pipeline.
4. Compare baseline and advanced classification models.
5. Tune model hyperparameters using cross-validation.
6. Build ensemble models.
7. Optimize classification thresholds.
8. Analyze model errors and feature importance.
9. Support reproducibility through config files, CLI commands, tests, and Docker.

---

## Repository Structure

```text
customer-churn-prediction/
│
├── configs/
│   └── default.yaml
│
├── data/
│   ├── raw/
│   │   └── customer_churn.csv
│   └── processed/
│       ├── churn_clean_v1.csv
│       ├── train/
│       ├── val/
│       └── test/
│
├── models/
│   ├── tuned/
│   └── ensemble/
│
├── notebooks/
│   ├── 01_project_introduction.ipynb
│   ├── 02_data_audit.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_exploratory_data_analysis.ipynb
│   ├── 05_modeling_prep.ipynb
│   ├── 06_baseline_modeling.ipynb
│   ├── 07_advanced_models.ipynb
│   ├── 08_hyperparameter_tuning.ipynb
│   ├── 09_ensemble_modeling.ipynb
│   └── 10_final_evaluation_diagnostics.ipynb
│
├── outputs/
│   ├── eda/
│   ├── modeling/
│   ├── tuning/
│   ├── ensemble/
│   └── final_evaluation/
│
├── src/
│   └── churn/
│       ├── analysis/
│       ├── data/
│       ├── evaluation/
│       ├── features/
│       ├── modeling/
│       ├── cli.py
│       ├── config.py
│       ├── pipeline.py
│       └── utils.py
│
├── tests/
│
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── .dockerignore
├── .pre-commit-config.yaml
└── README.md
```

---

## Data

The project expects the raw dataset at:

```text
data/raw/customer_churn.csv
```

The dataset should contain the original Telco churn columns, including:

```text
customerID
gender
SeniorCitizen
Partner
Dependents
tenure
PhoneService
MultipleLines
InternetService
OnlineSecurity
OnlineBackup
DeviceProtection
TechSupport
StreamingTV
StreamingMovies
Contract
PaperlessBilling
PaymentMethod
MonthlyCharges
TotalCharges
Churn
```

During preprocessing, raw column names are standardized to snake_case. For example:

```text
customerID      -> customer_id
SeniorCitizen   -> senior_citizen
MonthlyCharges  -> monthly_charges
TotalCharges    -> total_charges
Churn           -> churn
```

---

## Configuration

Most project settings are controlled by:

```text
configs/default.yaml
```

This file defines:

* raw and processed data paths
* target column
* identifier column
* column standardization mapping
* binary columns
* categorical columns
* numerical columns
* preprocessing settings
* EDA settings
* train/validation/test split settings
* model hyperparameters
* hyperparameter tuning grids
* ensemble settings
* output directories

This makes the workflow easier to rerun and reduces hardcoded paths inside notebooks and scripts.

---

## Installation

### 1. Create and activate a virtual environment

```bash
python -m venv .churn
source .churn/bin/activate
```

On Windows:

```bash
python -m venv .churn
.churn\Scripts\activate
```

### 2. Install the project in editable mode

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

This installs the package and exposes the CLI command:

```bash
churn
```

### 3. Verify installation

```bash
churn --help
```

---

## CLI Commands

The project includes a command-line interface for reproducible execution.

```bash
churn audit
churn preprocess
churn eda
churn modeling-prep
churn baseline
churn advanced-models
churn tune
churn ensemble
churn interpret
churn all-fast
churn all
```

Each command accepts a config path:

```bash
churn preprocess --config configs/default.yaml
```

---

## Recommended Workflow

### 1. Audit raw data

```bash
churn audit --config configs/default.yaml
```

This checks:

* dataset shape
* missing values
* blank strings
* duplicate rows
* duplicate customer IDs
* categorical values
* numerical summaries

Output:

```text
outputs/audit_summary.json
```

---

### 2. Run preprocessing

```bash
churn preprocess --config configs/default.yaml
```

This performs:

* column standardization
* `total_charges` conversion and imputation
* binary encoding
* service-category standardization
* contract encoding
* one-hot encoding
* numerical scaling

Output:

```text
data/processed/churn_clean_v1.csv
outputs/preprocessing_summary.json
```

---

### 3. Run EDA

```bash
churn eda --config configs/default.yaml
```

This creates reusable EDA tables and summaries.

Output folder:

```text
outputs/eda/
```

Example outputs:

```text
churn_distribution.csv
binary_churn_rates.csv
churn_correlations.csv
candidate_features.txt
```

---

### 4. Prepare modeling splits

```bash
churn modeling-prep --config configs/default.yaml
```

This creates reproducible train/validation/test splits.

Output files:

```text
data/processed/train/X_train.csv
data/processed/train/y_train.csv
data/processed/val/X_val.csv
data/processed/val/y_val.csv
data/processed/test/X_test.csv
data/processed/test/y_test.csv
```

It also saves:

```text
outputs/modeling_prep/feature_columns.txt
outputs/modeling_prep/split_summary.json
```

---

### 5. Train baseline model

```bash
churn baseline --config configs/default.yaml
```

This trains and evaluates a Logistic Regression baseline.

Output folder:

```text
outputs/modeling/
```

---

### 6. Train advanced models

```bash
churn advanced-models --config configs/default.yaml
```

This trains and compares:

* Random Forest
* XGBoost
* Neural Network / MLP

Output folder:

```text
outputs/modeling/
```

---

### 7. Run hyperparameter tuning

```bash
churn tune --config configs/default.yaml
```

This tunes configured models using cross-validation.

By default it uses **Bayesian optimization** (scikit-optimize `BayesSearchCV`),
which models the relationship between hyperparameters and validation score and
proposes the next configuration to try, instead of sampling blindly. This is
more sample-efficient than the previous randomized/grid search. The optimizer
is selected with `tuning.search_type` in `configs/default.yaml`:

```text
bayesian    -> BayesSearchCV over tuning.bayes_spaces (default)
randomized  -> RandomizedSearchCV over tuning.param_grids
grid        -> GridSearchCV over tuning.param_grids
```

Output folders:

```text
outputs/tuning/
models/tuned/
```

Example outputs:

```text
outputs/tuning/tuning_validation_results.csv
outputs/tuning/tuned_model_paths.json
models/tuned/logistic_regression.joblib
models/tuned/random_forest.joblib
models/tuned/xgboost.joblib
models/tuned/neural_network.joblib
```

Note: this step can take several minutes depending on the search space.

---

### 8. Run ensemble modeling

```bash
churn ensemble --config configs/default.yaml
```

This builds and compares:

* weighted probability ensemble
* soft voting ensemble
* stacking ensemble

It also performs threshold optimization.

Output folders:

```text
outputs/ensemble/
models/ensemble/
```

Example outputs:

```text
outputs/ensemble/ensemble_validation_results.csv
outputs/ensemble/weighted_threshold_metrics.csv
outputs/ensemble/ensemble_weights.json
outputs/ensemble/weighted_best_threshold.json
models/ensemble/soft_voting_ensemble.joblib
models/ensemble/stacking_ensemble.joblib
```

---

### 9. Run interpretability analysis

```bash
churn interpret --config configs/default.yaml
```

This loads the tuned models and explains them on the validation split using
two complementary methods:

* **Permutation importance** (model agnostic, computed for every tuned model).
* **SHAP** feature contributions (exact tree explainer for Random Forest and
  XGBoost, linear explainer for Logistic Regression; the neural network is
  covered by permutation importance).

Each method is normalized to a comparable importance share and combined with
the models' built-in importances/coefficients into a single comparison table.

Output folder:

```text
outputs/interpretability/
```

Example outputs:

```text
outputs/interpretability/permutation_importance_<model>.csv
outputs/interpretability/shap_mean_abs_<model>.csv
outputs/interpretability/feature_importance_methods_comparison.csv
outputs/interpretability/interpretability_summary.json
```

Note: `churn interpret` requires `churn tune` to have produced the tuned
models under `models/tuned/`.

---

## Fast vs Full Pipeline

### Fast pipeline

```bash
churn all-fast --config configs/default.yaml
```

Runs:

1. audit
2. preprocessing
3. EDA
4. modeling prep
5. baseline model
6. advanced models

This skips slower tuning and ensemble steps.

### Full pipeline

```bash
churn all --config configs/default.yaml
```

Runs the full workflow, including tuning, ensemble modeling, and
interpretability analysis.

This can take longer because hyperparameter tuning uses cross-validation.

---

## Notebooks

The notebooks provide a readable walkthrough of the pipeline.

| Notebook                                | Purpose                                                                  |
| --------------------------------------- | ------------------------------------------------------------------------ |
| `01_project_introduction.ipynb`         | Initial dataset overview and project framing                             |
| `02_data_audit.ipynb`                   | Missing values, duplicates, categorical/numerical audit                  |
| `03_data_preprocessing.ipynb`           | Cleaning, encoding, scaling, and processed data export                   |
| `04_exploratory_data_analysis.ipynb`    | Churn distribution, correlations, churn-rate patterns                    |
| `05_modeling_prep.ipynb`                | Feature selection and train/validation/test split creation               |
| `06_baseline_modeling.ipynb`            | Logistic Regression baseline                                             |
| `07_advanced_models.ipynb`              | Random Forest, XGBoost, Neural Network comparison                        |
| `08_hyperparameter_tuning.ipynb`        | Bayesian / cross-validated tuning workflow                               |
| `09_ensemble_modeling.ipynb`            | Weighted, soft-voting, and stacking ensembles                            |
| `10_final_evaluation_diagnostics.ipynb` | Error analysis, calibration, probability diagnostics, feature importance |
| `11_interpretability_and_bayesian_search.ipynb` | Bayesian search results, SHAP, and permutation importance        |

The notebooks call functions from `src/churn/` instead of duplicating all logic inside notebook cells.

---

## Source Modules

### `src/churn/data/`

Data loading, auditing, standardization, and cleaning.

Key files:

```text
loading.py
standardization.py
audit.py
cleaning.py
```

### `src/churn/features/`

Preprocessing and splitting.

Key files:

```text
preprocessing.py
splitting.py
```

### `src/churn/analysis/`

EDA, metrics, plotting, diagnostics, and interpretability utilities.

Key files:

```text
eda.py
metrics.py
plots.py
diagnostics.py
interpretability.py
```

### `src/churn/modeling/`

Training, tuning, and ensemble modeling.

Key files:

```text
train.py
tune.py
ensemble.py
```

### `src/churn/evaluation/`

Metrics, plots, and diagnostics.

Key files:

```text
metrics.py
plots.py
diagnostics.py
```

---

## Testing

Run all tests:

```bash
pytest
```

Or:

```bash
make test
```

The test suite covers:

* config loading
* path resolution
* column standardization
* raw data loading
* data auditing
* cleaning
* preprocessing
* train/validation/test splitting
* model training utilities
* evaluation metrics
* plotting utilities
* diagnostics

---

## Formatting and Pre-Commit

Run formatting:

```bash
make format
```

Run linting:

```bash
make lint
```

Run pre-commit checks:

```bash
make precommit
```

Install pre-commit hooks:

```bash
pre-commit install
```

---

## Docker

Build the image:

```bash
docker build -t customer-churn .
```

Show CLI help inside Docker:

```bash
docker run --rm customer-churn
```

or:

```bash
docker run --rm customer-churn churn --help
```

Run the fast pipeline inside Docker:

```bash
docker run --rm -v "$(pwd)":/app customer-churn churn all-fast --config configs/default.yaml
```

Run the full pipeline inside Docker:

```bash
docker run --rm -v "$(pwd)":/app customer-churn churn all --config configs/default.yaml
```

Note: the full pipeline can be slow because it includes hyperparameter tuning.

---

## Makefile Commands

Useful shortcuts:

```bash
make install
make test
make lint
make format
make precommit
make audit
make preprocess
make modeling-prep
make tune
make ensemble
make docker-build
make docker-help
make docker-run-preprocess
```

---

## Important Outputs

### Data outputs

```text
data/processed/churn_clean_v1.csv
data/processed/train/X_train.csv
data/processed/train/y_train.csv
data/processed/val/X_val.csv
data/processed/val/y_val.csv
data/processed/test/X_test.csv
data/processed/test/y_test.csv
```

### EDA outputs

```text
outputs/eda/
```

### Modeling outputs

```text
outputs/modeling/
```

### Tuning outputs

```text
outputs/tuning/
models/tuned/
```

### Ensemble outputs

```text
outputs/ensemble/
models/ensemble/
```

### Interpretability outputs

```text
outputs/interpretability/permutation_importance_<model>.csv
outputs/interpretability/shap_mean_abs_<model>.csv
outputs/interpretability/feature_importance_methods_comparison.csv
outputs/interpretability/interpretability_summary.json
```

### Final diagnostics

```text
outputs/final_evaluation/
```

Example diagnostic outputs:

```text
validation_prediction_diagnostics.csv
validation_error_summary.csv
validation_calibration_table.csv
feature_importance_comparison.csv
```

---

## Main Modeling Findings

The strongest churn predictors are generally related to:

* contract type
* tenure
* monthly charges
* total charges
* internet service type
* payment method
* online security/support services

The results show that many models have similar ROC-AUC performance, but differ in precision and recall. This means the practical choice of model depends on the business goal.

For example:

* If the goal is to catch as many churners as possible, use a lower threshold and prioritize recall.
* If the goal is to avoid unnecessary retention offers, use a higher threshold and prioritize precision.
* If the goal is balanced performance, optimize F1 score.

---

## Reproducibility Notes

This project was refactored to avoid hidden notebook assumptions.

The reproducible workflow now depends on:

* explicit config files
* source-code functions
* standardized paths
* tests
* CLI commands
* Docker execution
* saved output artifacts

This makes it possible to rerun the project from raw data through final modeling outputs.

---

## Known Notes

* Hyperparameter tuning may take several minutes.
* Neural network tuning may produce convergence warnings. These are common and do not necessarily mean the run failed.
* Docker full-pipeline execution may be slower than local execution.
* The project assumes the raw dataset is available at `data/raw/customer_churn.csv`.

---

## Example End-to-End Run

From a clean environment:

```bash
python -m venv .churn
source .churn/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

churn all-fast --config configs/default.yaml
pytest
```

For the full modeling workflow:

```bash
churn all --config configs/default.yaml
```

---

## Project Status

The project now includes:

* reproducible data pipeline
* source-backed notebooks
* train/validation/test splits
* baseline and advanced models
* hyperparameter tuning
* ensemble models
* threshold optimization
* final diagnostics
* CLI commands
* tests
* Docker support
