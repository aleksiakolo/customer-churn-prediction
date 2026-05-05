from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from churn.data.standardization import standardize_column_names

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


@pytest.fixture()
def raw_churn_df() -> pd.DataFrame:
    """Create a small raw churn DataFrame with original dataset column names.

    Args:
        None.

    Returns:
        Small raw churn DataFrame.
    """
    return pd.DataFrame(
        {
            "customerID": ["0001-A", "0002-B", "0003-C", "0004-D"],
            "gender": ["Female", "Male", "Female", "Male"],
            "SeniorCitizen": [0, 1, 0, 0],
            "Partner": ["Yes", "No", "No", "Yes"],
            "Dependents": ["No", "No", "Yes", "Yes"],
            "tenure": [1, 0, 12, 24],
            "PhoneService": ["No", "Yes", "Yes", "Yes"],
            "MultipleLines": ["No phone service", "No", "Yes", "No"],
            "InternetService": ["DSL", "Fiber optic", "No", "DSL"],
            "OnlineSecurity": ["No", "No", "No internet service", "Yes"],
            "OnlineBackup": ["Yes", "No", "No internet service", "No"],
            "DeviceProtection": ["No", "Yes", "No internet service", "No"],
            "TechSupport": ["No", "No", "No internet service", "Yes"],
            "StreamingTV": ["No", "Yes", "No internet service", "No"],
            "StreamingMovies": ["No", "Yes", "No internet service", "Yes"],
            "Contract": ["Month-to-month", "One year", "Two year", "Month-to-month"],
            "PaperlessBilling": ["Yes", "No", "No", "Yes"],
            "PaymentMethod": [
                "Electronic check",
                "Mailed check",
                "Credit card (automatic)",
                "Bank transfer (automatic)",
            ],
            "MonthlyCharges": [29.85, 56.95, 20.00, 80.00],
            "TotalCharges": ["29.85", " ", "240.00", "1920.00"],
            "Churn": ["No", "Yes", "No", "Yes"],
        }
    )


@pytest.fixture()
def sample_config(tmp_path: Path) -> dict[str, Any]:
    """Create a small project config dictionary for tests.

    Args:
        tmp_path: Temporary pytest path.

    Returns:
        Test configuration dictionary.
    """
    return {
        "project": {
            "name": "customer-churn-prediction",
            "root": str(tmp_path),
        },
        "data": {
            "raw_path": "data/raw/customer_churn.csv",
            "processed_path": "data/processed/churn_clean_v1.csv",
            "audit_summary_path": "outputs/audit_summary.json",
            "preprocessing_summary_path": "outputs/preprocessing_summary.json",
            "id_column": "customer_id",
            "target_column": "churn",
        },
        "standardization": {
            "column_renames": {
                "customerID": "customer_id",
                "gender": "gender",
                "SeniorCitizen": "senior_citizen",
                "Partner": "partner",
                "Dependents": "dependents",
                "tenure": "tenure",
                "PhoneService": "phone_service",
                "MultipleLines": "multiple_lines",
                "InternetService": "internet_service",
                "OnlineSecurity": "online_security",
                "OnlineBackup": "online_backup",
                "DeviceProtection": "device_protection",
                "TechSupport": "tech_support",
                "StreamingTV": "streaming_tv",
                "StreamingMovies": "streaming_movies",
                "Contract": "contract",
                "PaperlessBilling": "paperless_billing",
                "PaymentMethod": "payment_method",
                "MonthlyCharges": "monthly_charges",
                "TotalCharges": "total_charges",
                "Churn": "churn",
            }
        },
        "columns": {
            "total_charges_column": "total_charges",
            "tenure_column": "tenure",
            "monthly_charges_column": "monthly_charges",
            "contract_column": "contract",
            "binary_columns": [
                "partner",
                "dependents",
                "phone_service",
                "paperless_billing",
                "churn",
            ],
            "no_service_columns": [
                "multiple_lines",
                "online_security",
                "online_backup",
                "device_protection",
                "tech_support",
                "streaming_tv",
                "streaming_movies",
            ],
            "categorical_columns": [
                "gender",
                "multiple_lines",
                "internet_service",
                "online_security",
                "online_backup",
                "device_protection",
                "tech_support",
                "streaming_tv",
                "streaming_movies",
                "payment_method",
            ],
            "numeric_columns": [
                "tenure",
                "monthly_charges",
                "total_charges",
            ],
            "identifier_columns": [
                "customer_id",
            ],
        },
        "feature_groups": {
            "identifier": ["customer_id"],
            "demographics": [
                "gender",
                "senior_citizen",
                "partner",
                "dependents",
            ],
            "account": [
                "tenure",
                "contract",
                "paperless_billing",
                "payment_method",
            ],
            "phone_services": [
                "phone_service",
                "multiple_lines",
            ],
            "internet_services": [
                "internet_service",
                "online_security",
                "online_backup",
                "device_protection",
                "tech_support",
                "streaming_tv",
                "streaming_movies",
            ],
            "billing": [
                "monthly_charges",
                "total_charges",
            ],
            "target": [
                "churn",
            ],
        },
        "mappings": {
            "binary": {
                "Yes": 1,
                "No": 0,
            },
            "contract": {
                "Month-to-month": 0,
                "One year": 1,
                "Two year": 2,
            },
            "no_service_replacements": {
                "No internet service": "No",
                "No phone service": "No",
            },
        },
        "preprocessing": {
            "drop_first": True,
            "add_scaled_columns": True,
        },
    }


@pytest.fixture()
def standardized_churn_df(
    raw_churn_df: pd.DataFrame,
    sample_config: dict[str, Any],
) -> pd.DataFrame:
    """Create a standardized churn DataFrame.

    Args:
        raw_churn_df: Raw test DataFrame.
        sample_config: Test configuration dictionary.

    Returns:
        Standardized test DataFrame.
    """
    standardized_df, _ = standardize_column_names(raw_churn_df, sample_config)

    return standardized_df


@pytest.fixture()
def config_file(
    tmp_path: Path,
    sample_config: dict[str, Any],
    raw_churn_df: pd.DataFrame,
) -> Path:
    """Create a temporary config file and raw data file.

    Args:
        tmp_path: Temporary pytest path.
        sample_config: Test configuration dictionary.
        raw_churn_df: Raw test DataFrame.

    Returns:
        Path to the temporary YAML config file.
    """
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_dir / "customer_churn.csv"
    raw_churn_df.to_csv(raw_path, index=False)

    config_dir = tmp_path / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    config_path = config_dir / "default.yaml"

    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(sample_config, file)

    return config_path
