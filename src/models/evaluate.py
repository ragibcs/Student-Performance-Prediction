"""Model evaluation utilities for Student Performance Prediction.

Calculates Accuracy, Precision, Recall, F1-Score, and ROC-AUC,
and generates comparison visualization charts.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix, classification_report
)


def compute_metrics(y_true, y_pred, y_proba, model_name: str) -> dict:
    """Computes standard binary classification metrics."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_proba) if y_proba is not None else np.nan

    return {
        'Model': model_name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1,
        'ROC-AUC': auc
    }


def plot_model_comparison(comparison_df: pd.DataFrame, save_path: str = 'reports/figures/06_model_comparison_bar.png'):
    """Generates a grouped bar chart comparing models across all metrics."""
    df_melted = comparison_df.melt(id_vars=['Model'], var_name='Metric', value_name='Score')

    plt.figure(figsize=(12, 6))
    sns.set_theme(style='whitegrid')
    ax = sns.barplot(data=df_melted, x='Model', y='Score', hue='Metric', palette='viridis')

    plt.title('Model Performance Benchmark Comparison', fontsize=14, pad=15)
    plt.ylim(0, 1.05)
    plt.ylabel('Score')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    for p in ax.patches:
        height = p.get_height()
        if not np.isnan(height) and height > 0:
            ax.annotate(f'{height:.2f}',
                        (p.get_x() + p.get_width() / 2., height / 2.0),
                        ha='center', va='center', fontsize=8, color='white', fontweight='bold', rotation=90)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_roc_curves(models_dict: dict, X_test, y_test, save_path: str = 'reports/figures/07_roc_curves_comparison.png'):
    """Plots overlay ROC curves for all evaluated models."""
    plt.figure(figsize=(9, 7))

    for name, model in models_dict.items():
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            auc = roc_auc_score(y_test, y_proba)
            plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', linewidth=2)

    plt.plot([0, 1], [0, 1], 'k--', label='Random Chance (AUC = 0.500)')
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Recall)')
    plt.title('ROC Curves Comparison Across Candidate Models', fontsize=14)
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
