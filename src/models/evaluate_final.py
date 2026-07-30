"""Final Model Evaluation Report Generator for Student Performance Prediction.

Loads the exported student_pipeline_v1.pkl model, computes Accuracy, Precision, Recall, F1 Score,
prints a text Classification Report, and saves Confusion Matrix and ROC Curve figures.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)


def generate_final_evaluation(model_path: str = 'models/student_pipeline_v1.pkl',
                               raw_data_path: str = 'data/raw/student-mat.csv',
                               reports_dir: str = 'reports/figures'):
    """Evaluates final pipeline model and outputs reports and plots."""
    print("=== LOADING FINAL EVALUATION MODEL PIPELINE ===")
    pipeline = joblib.load(model_path)

    # Load Data & Stratified Test Split
    df = pd.read_csv(raw_data_path, sep=';')
    df['passed'] = (df['G3'] >= 10).astype(int)

    y = df['passed']
    X = df.drop(columns=['G3', 'passed'])

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Predictions & Probabilities
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    # Metrics Computation
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    print("\n=======================================================")
    print("        FINAL MODEL PERFORMANCE SUMMARY METRICS         ")
    print("=======================================================")
    print(f"  • Accuracy:        {acc:.4f} ({acc * 100:.2f}%)")
    print(f"  • Precision:       {prec:.4f} ({prec * 100:.2f}%)")
    print(f"  • Recall:          {rec:.4f} ({rec * 100:.2f}%)")
    print(f"  • F1-Score:        {f1:.4f}")
    print(f"  • ROC-AUC Score:   {auc:.4f}")
    print("=======================================================\n")

    print("=== FULL CLASSIFICATION REPORT ===")
    cls_report = classification_report(y_test, y_pred, target_names=['Fail (<10)', 'Pass (>=10)'])
    print(cls_report)

    print("=== CONFUSION MATRIX ===")
    print(f"  True Negatives (TN - Correct Fail):  {cm[0, 0]}")
    print(f"  False Positives (FP - False Pass):   {cm[0, 1]}")
    print(f"  False Negatives (FN - False Fail):   {cm[1, 0]}")
    print(f"  True Positives (TP - Correct Pass):  {cm[1, 1]}\n")

    os.makedirs(reports_dir, exist_ok=True)

    # 1. Generate & Save Confusion Matrix Plot
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.set_theme(style='white')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Predicted Fail', 'Predicted Pass'],
                yticklabels=['Actual Fail', 'Actual Pass'], ax=ax,
                annot_kws={'size': 16, 'weight': 'bold'})
    ax.set_title('Final Model Confusion Matrix', fontsize=14, pad=15)
    plt.tight_layout()
    cm_path = os.path.join(reports_dir, '10_confusion_matrix.png')
    plt.savefig(cm_path, dpi=300)
    plt.close()

    # 2. Generate & Save ROC Curve Plot
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.set_theme(style='whitegrid')
    ax.plot(fpr, tpr, color='#27ae60', lw=2.5, label=f'Tuned XGBoost Pipeline (AUC = {auc:.4f})')
    ax.plot([0, 1], [0, 1], color='#7f8c8d', lw=1.5, linestyle='--', label='Random Classifier (AUC = 0.5000)')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    ax.set_ylabel('True Positive Rate (Recall)', fontsize=12)
    ax.set_title('Final Model Receiver Operating Characteristic (ROC) Curve', fontsize=14, pad=15)
    ax.legend(loc='lower right', fontsize=11)
    plt.tight_layout()
    roc_path = os.path.join(reports_dir, '11_final_roc_curve.png')
    plt.savefig(roc_path, dpi=300)
    plt.close()

    print(f"[SUCCESS] Saved Confusion Matrix Plot to: {cm_path}")
    print(f"[SUCCESS] Saved Final ROC Curve Plot to:  {roc_path}")


if __name__ == '__main__':
    generate_final_evaluation()
