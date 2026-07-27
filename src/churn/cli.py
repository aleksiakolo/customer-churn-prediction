from __future__ import annotations

import argparse
from pathlib import Path

from churn.analysis.eda import run_eda_summary
from churn.analysis.interpretability import run_interpretability_analysis
from churn.features.splitting import run_modeling_prep
from churn.modeling.ensemble import run_ensemble_modeling
from churn.modeling.train import run_advanced_models, run_baseline_modeling
from churn.modeling.tune import run_hyperparameter_tuning
from churn.pipeline import run_data_audit, run_preprocessing_pipeline


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser.

    Args:
        None.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Customer churn prediction project CLI.",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    audit_parser = subparsers.add_parser(
        "audit",
        help="Run raw data intake and audit checks.",
    )
    audit_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the YAML config file.",
    )

    preprocess_parser = subparsers.add_parser(
        "preprocess",
        help="Run cleaning and preprocessing pipeline.",
    )
    preprocess_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the YAML config file.",
    )

    eda_parser = subparsers.add_parser(
        "eda",
        help="Run EDA summary generation.",
    )
    eda_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the YAML config file.",
    )

    modeling_prep_parser = subparsers.add_parser(
        "modeling-prep",
        help="Run modeling feature selection and train/validation/test split.",
    )
    modeling_prep_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the YAML config file.",
    )
    baseline_parser = subparsers.add_parser(
        "baseline",
        help="Run baseline Logistic Regression modeling.",
    )
    baseline_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the YAML config file.",
    )

    advanced_parser = subparsers.add_parser(
        "advanced-models",
        help="Run Random Forest, XGBoost, and Neural Network models.",
    )
    advanced_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the YAML config file.",
    )

    tune_parser = subparsers.add_parser(
        "tune",
        help="Run hyperparameter tuning for configured models.",
    )
    tune_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the YAML config file.",
    )

    ensemble_parser = subparsers.add_parser(
        "ensemble",
        help="Run ensemble modeling using tuned models.",
    )
    ensemble_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the YAML config file.",
    )

    interpret_parser = subparsers.add_parser(
        "interpret",
        help="Run SHAP and permutation-importance analysis on tuned models.",
    )
    interpret_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the YAML config file.",
    )

    all_parser = subparsers.add_parser(
        "all",
        help="Run the full churn pipeline from preprocessing through ensemble modeling.",
    )
    all_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the YAML config file.",
    )

    all_fast_parser = subparsers.add_parser(
        "all-fast",
        help="Run the faster churn pipeline without tuning or ensembles.",
    )
    all_fast_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the YAML config file.",
    )

    return parser


def main() -> None:
    """Run the CLI entry point.

    Args:
        None.
    """
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "audit":
        summary = run_data_audit(args.config)
        shape = summary["audit"]["shape"]
        print(f"Audit complete. Dataset shape: {shape}")

    elif args.command == "preprocess":
        processed_df, summary = run_preprocessing_pipeline(args.config)
        print(f"Preprocessing complete. Output shape: {processed_df.shape}")
        print(f"Saved processed data to: {summary['processed_path']}")

    elif args.command == "eda":
        eda_outputs = run_eda_summary(args.config)
        print("EDA complete.")
        print("Generated outputs:")
        for key in eda_outputs:
            print(f"- {key}")

    elif args.command == "modeling-prep":
        summary = run_modeling_prep(args.config)
        print("Modeling prep complete.")
        print(f"Number of features: {summary['n_features']}")
        print(f"Saved split summary to: {summary['split_summary_path']}")

    elif args.command == "baseline":
        results = run_baseline_modeling(args.config)
        print("Baseline modeling complete.")
        print("Validation metrics:")
        print(results["validation_metrics"])
        print("Test metrics:")
        print(results["test_metrics"])

    elif args.command == "advanced-models":
        results = run_advanced_models(args.config)
        print("Advanced modeling complete.")
        print(results["validation_results"])

    elif args.command == "tune":
        outputs = run_hyperparameter_tuning(args.config)
        print("Tuning complete.")
        print(outputs["results_path"])

    elif args.command == "ensemble":
        outputs = run_ensemble_modeling(args.config)
        print("Ensemble modeling complete.")
        print(outputs["ensemble_results"])

    elif args.command == "interpret":
        outputs = run_interpretability_analysis(args.config)
        print("Interpretability analysis complete.")
        print(f"Saved comparison table to: {outputs['comparison_path']}")
        for model_name, model_summary in outputs["summary"]["models"].items():
            explainer = model_summary["shap_explainer"] or "permutation-only"
            print(f"- {model_name}: SHAP={explainer}")

    elif args.command == "all-fast":
        run_data_audit(args.config)
        run_preprocessing_pipeline(args.config)
        run_eda_summary(args.config)
        run_modeling_prep(args.config)
        run_baseline_modeling(args.config)
        run_advanced_models(args.config)
        print("Fast churn pipeline complete.")

    elif args.command == "all":
        run_data_audit(args.config)
        run_preprocessing_pipeline(args.config)
        run_eda_summary(args.config)
        run_modeling_prep(args.config)
        run_baseline_modeling(args.config)
        run_advanced_models(args.config)
        run_hyperparameter_tuning(args.config)
        run_ensemble_modeling(args.config)
        run_interpretability_analysis(args.config)
        print("Full churn pipeline complete.")


if __name__ == "__main__":
    main()
