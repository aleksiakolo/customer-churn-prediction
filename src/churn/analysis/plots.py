from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve


def plot_churn_distribution(
    df: pd.DataFrame,
    target_column: str,
) -> Any:
    """Plot the churn target distribution.

    Args:
        df: Input DataFrame.
        target_column: Name of the churn target column.

    Returns:
        Matplotlib axes object.
    """
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x=target_column)
    ax.set_title("Churn Distribution")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Number of Customers")
    plt.tight_layout()

    return ax


def plot_numeric_distribution_by_churn(
    df: pd.DataFrame,
    numeric_column: str,
    target_column: str,
) -> Any:
    """Plot a numeric feature distribution by churn.

    Args:
        df: Input DataFrame.
        numeric_column: Numeric feature to plot.
        target_column: Name of the churn target column.

    Returns:
        Matplotlib axes object.
    """
    plt.figure(figsize=(7, 4))
    ax = sns.histplot(
        data=df,
        x=numeric_column,
        hue=target_column,
        kde=True,
        bins=30,
    )
    ax.set_title(f"Distribution of {numeric_column} by Churn")
    plt.tight_layout()

    return ax


def plot_numeric_boxplot_by_churn(
    df: pd.DataFrame,
    numeric_column: str,
    target_column: str,
) -> Any:
    """Plot a numeric feature boxplot by churn.

    Args:
        df: Input DataFrame.
        numeric_column: Numeric feature to plot.
        target_column: Name of the churn target column.

    Returns:
        Matplotlib axes object.
    """
    plt.figure(figsize=(6, 4))
    ax = sns.boxplot(
        data=df,
        x=target_column,
        y=numeric_column,
    )
    ax.set_title(f"{numeric_column} by Churn")
    plt.tight_layout()

    return ax


def plot_binary_churn_rate_differences(
    binary_churn_rates: pd.DataFrame,
    top_n: int = 12,
) -> Any:
    """Plot largest churn-rate differences for binary features.

    Args:
        binary_churn_rates: DataFrame with binary churn-rate differences.
        top_n: Number of features to plot.

    Returns:
        Matplotlib axes object.
    """
    plot_df = binary_churn_rates.dropna(subset=["difference"]).head(top_n)

    plt.figure(figsize=(8, 6))
    ax = sns.barplot(
        data=plot_df,
        x="difference",
        y="feature",
    )
    ax.set_title("Largest Positive Churn Rate Differences by Binary Feature")
    ax.set_xlabel("Churn Rate Difference")
    ax.set_ylabel("Feature")
    plt.tight_layout()

    return ax


def plot_churn_rate_by_group(
    churn_rate_df: pd.DataFrame,
    group_column: str,
    title: str,
) -> Any:
    """Plot churn rate by a group column.

    Args:
        churn_rate_df: DataFrame with group column and churn_rate column.
        group_column: Name of the group column.
        title: Plot title.

    Returns:
        Matplotlib axes object.
    """
    plt.figure(figsize=(7, 4))
    ax = sns.barplot(
        data=churn_rate_df,
        x=group_column,
        y="churn_rate",
    )
    ax.set_title(title)
    ax.set_xlabel(group_column)
    ax.set_ylabel("Churn Rate")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    return ax


def plot_correlation_matrix(
    correlation_df: pd.DataFrame,
) -> Any:
    """Plot a correlation matrix heatmap.

    Args:
        correlation_df: Correlation matrix DataFrame.

    Returns:
        Matplotlib axes object.
    """
    plt.figure(figsize=(14, 10))
    ax = sns.heatmap(
        correlation_df,
        cmap="coolwarm",
        center=0,
    )
    ax.set_title("Correlation Matrix")
    plt.tight_layout()

    return ax


def plot_churn_correlations(
    churn_correlations: pd.Series,
    top_n: int = 15,
) -> Any:
    """Plot strongest correlations with churn.

    Args:
        churn_correlations: Series of feature correlations with churn.
        top_n: Number of correlations to plot.

    Returns:
        Matplotlib axes object.
    """
    plot_series = churn_correlations.head(top_n).sort_values()

    plt.figure(figsize=(8, 6))
    ax = plot_series.plot(kind="barh")
    ax.set_title("Top Absolute Correlations with Churn")
    ax.set_xlabel("Correlation with Churn")
    plt.tight_layout()

    return ax


def plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: pd.Series,
    title: str = "Confusion Matrix",
) -> Any:
    """Plot a confusion matrix heatmap.

    Args:
        y_true: True target values.
        y_pred: Predicted class labels.
        title: Plot title.

    Returns:
        Matplotlib axes object.
    """
    matrix = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(5, 4))
    ax = sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    plt.tight_layout()

    return ax


def plot_roc_curve(
    y_true: pd.Series,
    y_proba: pd.Series,
    title: str = "ROC Curve",
    label: str | None = None,
) -> Any:
    """Plot a ROC curve.

    Args:
        y_true: True target values.
        y_proba: Predicted positive-class probabilities.
        title: Plot title.
        label: Optional curve label.

    Returns:
        Matplotlib axes object.
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)

    plt.figure(figsize=(6, 4))

    if label is None:
        label = "Model"

    ax = plt.gca()
    ax.plot(fpr, tpr, label=label)
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()

    return ax


def plot_precision_recall_curve(
    y_true: pd.Series,
    y_proba: pd.Series,
    title: str = "Precision-Recall Curve",
    label: str | None = None,
) -> Any:
    """Plot a precision-recall curve.

    Args:
        y_true: True target values.
        y_proba: Predicted positive-class probabilities.
        title: Plot title.
        label: Optional curve label.

    Returns:
        Matplotlib axes object.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_proba)

    plt.figure(figsize=(6, 4))

    if label is None:
        label = "Model"

    ax = plt.gca()
    ax.plot(recall, precision, label=label)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()

    return ax


def plot_model_metrics(
    results: pd.DataFrame,
    model_column: str = "model",
) -> Any:
    """Plot model comparison metrics.

    Args:
        results: DataFrame with model metrics.
        model_column: Name of the model-name column.

    Returns:
        Matplotlib axes object.
    """
    metric_columns = []

    for column in results.columns:
        if column != model_column:
            metric_columns.append(column)

    melted = results.melt(
        id_vars=model_column,
        value_vars=metric_columns,
        var_name="metric",
        value_name="score",
    )

    plt.figure(figsize=(10, 6))
    ax = sns.barplot(
        data=melted,
        x="metric",
        y="score",
        hue=model_column,
    )
    ax.set_title("Validation Metrics by Model")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    return ax


def plot_multiple_roc_curves(
    y_true: pd.Series,
    probabilities: dict[str, pd.Series],
    title: str = "ROC Curves",
) -> Any:
    """Plot ROC curves for multiple models.

    Args:
        y_true: True target values.
        probabilities: Mapping from model names to probabilities.
        title: Plot title.

    Returns:
        Matplotlib axes object.
    """
    plt.figure(figsize=(7, 5))
    ax = plt.gca()

    for model_name, y_proba in probabilities.items():
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        ax.plot(fpr, tpr, label=model_name)

    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()

    return ax


def plot_multiple_precision_recall_curves(
    y_true: pd.Series,
    probabilities: dict[str, pd.Series],
    title: str = "Precision-Recall Curves",
) -> Any:
    """Plot precision-recall curves for multiple models.

    Args:
        y_true: True target values.
        probabilities: Mapping from model names to probabilities.
        title: Plot title.

    Returns:
        Matplotlib axes object.
    """
    plt.figure(figsize=(7, 5))
    ax = plt.gca()

    for model_name, y_proba in probabilities.items():
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        ax.plot(recall, precision, label=model_name)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()

    return ax


def plot_multiple_confusion_matrices(
    y_true: pd.Series,
    predictions: dict[str, pd.Series],
) -> Any:
    """Plot confusion matrices for multiple models.

    Args:
        y_true: True target values.
        predictions: Mapping from model names to predicted labels.

    Returns:
        Matplotlib figure object.
    """
    n_models = len(predictions)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))

    if n_models == 1:
        axes = [axes]

    for axis, (model_name, y_pred) in zip(axes, predictions.items(), strict=False):
        matrix = confusion_matrix(y_true, y_pred)
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", ax=axis)
        axis.set_title(model_name)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")

    plt.tight_layout()

    return fig


def plot_feature_importance(
    importances: pd.Series,
    title: str,
    top_n: int = 15,
) -> Any:
    """Plot feature importance values.

    Args:
        importances: Feature importance Series.
        title: Plot title.
        top_n: Number of top features to plot.

    Returns:
        Matplotlib axes object.
    """
    plot_series = importances.sort_values().tail(top_n)

    plt.figure(figsize=(8, 8))
    ax = plot_series.plot(kind="barh")
    ax.set_title(title)
    plt.tight_layout()

    return ax


def plot_training_loss(
    loss_curve: list[float],
    title: str = "Training Loss",
) -> Any:
    """Plot a model training loss curve.

    Args:
        loss_curve: Sequence of loss values.
        title: Plot title.

    Returns:
        Matplotlib axes object.
    """
    plt.figure(figsize=(6, 4))
    ax = plt.gca()
    ax.plot(loss_curve)
    ax.set_title(title)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    plt.tight_layout()

    return ax


def plot_tuning_results(
    results: pd.DataFrame,
    metric_column: str = "validation_roc_auc",
) -> Any:
    """Plot tuned model validation results.

    Args:
        results: Tuning results DataFrame.
        metric_column: Metric column to plot.

    Returns:
        Matplotlib axes object.
    """
    plot_df = results.sort_values(by=metric_column, ascending=False)

    plt.figure(figsize=(8, 5))
    ax = sns.barplot(
        data=plot_df,
        x=metric_column,
        y="model",
    )
    ax.set_title(f"Tuned Model Comparison by {metric_column}")
    ax.set_xlabel(metric_column)
    ax.set_ylabel("Model")
    plt.tight_layout()

    return ax


def plot_threshold_metrics(
    threshold_table: pd.DataFrame,
) -> Any:
    """Plot threshold metrics.

    Args:
        threshold_table: DataFrame with threshold, precision, recall, and f1.

    Returns:
        Matplotlib axes object.
    """
    plt.figure(figsize=(8, 5))
    ax = plt.gca()

    for metric in ["precision", "recall", "f1"]:
        ax.plot(
            threshold_table["threshold"],
            threshold_table[metric],
            label=metric,
        )

    ax.set_title("Threshold Sensitivity")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.legend()
    plt.tight_layout()

    return ax


def plot_probability_distribution_by_actual(
    y_true: pd.Series,
    y_proba: pd.Series,
) -> Any:
    """Plot predicted probability distribution by actual class.

    Args:
        y_true: True target values.
        y_proba: Predicted probabilities.

    Returns:
        Matplotlib axes object.
    """
    plot_df = pd.DataFrame(
        {
            "actual": y_true.to_numpy(),
            "predicted_probability": y_proba.to_numpy(),
        }
    )

    plt.figure(figsize=(7, 4))
    ax = sns.histplot(
        data=plot_df,
        x="predicted_probability",
        hue="actual",
        bins=30,
        kde=True,
    )
    ax.set_title("Predicted Probability Distribution by Actual Class")
    plt.tight_layout()

    return ax


def plot_calibration_table(
    calibration_df: pd.DataFrame,
) -> Any:
    """Plot observed churn rate against predicted probability bins.

    Args:
        calibration_df: Calibration table from diagnostics.

    Returns:
        Matplotlib axes object.
    """
    plt.figure(figsize=(8, 5))
    ax = sns.lineplot(
        data=calibration_df,
        x="mean_predicted_probability",
        y="observed_churn_rate",
        marker="o",
    )
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_title("Calibration Check")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Churn Rate")
    plt.tight_layout()

    return ax


def plot_feature_importance_comparison(
    importance_df: pd.DataFrame,
    top_n: int = 20,
) -> Any:
    """Plot feature importance comparison across models.

    Args:
        importance_df: Combined feature importance table.
        top_n: Number of top features to show by mean importance.

    Returns:
        Matplotlib axes object.
    """
    top_features = (
        importance_df.groupby("feature")["importance"]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
        .index.tolist()
    )

    plot_df = importance_df[importance_df["feature"].isin(top_features)]

    plt.figure(figsize=(10, 7))
    ax = sns.barplot(
        data=plot_df,
        x="importance",
        y="feature",
        hue="model",
    )
    ax.set_title("Feature Importance Comparison")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    plt.tight_layout()

    return ax


def plot_permutation_importance(
    permutation_df: pd.DataFrame,
    title: str = "Permutation Importance",
    top_n: int = 15,
) -> Any:
    """Plot permutation importance with standard-deviation error bars.

    Args:
        permutation_df: Output of ``compute_permutation_importance`` with
            ``feature``, ``importance_mean``, and ``importance_std`` columns.
        title: Plot title.
        top_n: Number of top features to plot.

    Returns:
        Matplotlib axes object.
    """
    plot_df = permutation_df.sort_values(
        by="importance_mean",
        ascending=True,
    ).tail(top_n)

    plt.figure(figsize=(8, 8))
    ax = plt.gca()
    ax.barh(
        plot_df["feature"],
        plot_df["importance_mean"],
        xerr=plot_df["importance_std"],
        color="#4c72b0",
    )
    ax.set_title(title)
    ax.set_xlabel("Mean score drop when feature is permuted")
    ax.set_ylabel("Feature")
    plt.tight_layout()

    return ax


def plot_shap_bar(
    shap_importance_df: pd.DataFrame,
    title: str = "Mean Absolute SHAP Importance",
    top_n: int = 15,
) -> Any:
    """Plot mean absolute SHAP value per feature.

    Args:
        shap_importance_df: Output of ``mean_abs_shap_importance`` with
            ``feature`` and ``mean_abs_shap`` columns.
        title: Plot title.
        top_n: Number of top features to plot.

    Returns:
        Matplotlib axes object.
    """
    plot_df = shap_importance_df.sort_values(
        by="mean_abs_shap",
        ascending=True,
    ).tail(top_n)

    plt.figure(figsize=(8, 8))
    ax = plot_df.set_index("feature")["mean_abs_shap"].plot(
        kind="barh", color="#dd8452"
    )
    ax.set_title(title)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_ylabel("Feature")
    plt.tight_layout()

    return ax


def plot_importance_method_comparison(
    comparison_df: pd.DataFrame,
    model_name: str,
    top_n: int = 15,
) -> Any:
    """Compare normalized importance methods for a single model.

    Args:
        comparison_df: Long importance table with ``feature``, ``importance``,
            ``method``, and ``model`` columns.
        model_name: Model to plot.
        top_n: Number of top features (by mean importance across methods).

    Returns:
        Matplotlib axes object.
    """
    model_df = comparison_df[comparison_df["model"] == model_name]

    top_features = (
        model_df.groupby("feature")["importance"]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
        .index.tolist()
    )

    plot_df = model_df[model_df["feature"].isin(top_features)]

    plt.figure(figsize=(10, 8))
    ax = sns.barplot(
        data=plot_df,
        x="importance",
        y="feature",
        hue="method",
        order=top_features,
    )
    ax.set_title(f"Importance Method Comparison: {model_name}")
    ax.set_xlabel("Normalized importance share")
    ax.set_ylabel("Feature")
    plt.tight_layout()

    return ax
