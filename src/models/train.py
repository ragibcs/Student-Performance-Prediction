"""Model training and evaluation orchestrator for Student Performance Prediction.

Trains Logistic Regression, Decision Tree, Random Forest, and XGBoost,
compares metrics across holdout test set, and exports the best pipeline.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timezone

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.pipeline import Pipeline
from src.preprocessing.pipeline_builder import StudentFeatureEngineer, build_preprocessing_pipeline
from src.models.evaluate import compute_metrics, plot_model_comparison, plot_roc_curves


def train_and_compare_models(raw_data_path: str = 'data/raw/student-mat.csv',
                             artifacts_dir: str = 'models',
                             reports_dir: str = 'reports'):
    """Trains candidate models inside pipelines, evaluates performance, and saves the best model."""
    print("=== STARTING MODEL TRAINING & EVALUATION PIPELINE ===")

    # 1. Load Raw Data
    df = pd.read_csv(raw_data_path, sep=';')
    df['passed'] = (df['G3'] >= 10).astype(int)

    y = df['passed']
    X = df.drop(columns=['G3', 'passed'])

    # 2. Stratified Train-Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Dataset split: Train={X_train.shape[0]} samples, Test={X_test.shape[0]} samples.")

    # Identify numerical and categorical features for preprocessing pipeline
    engineer = StudentFeatureEngineer()
    X_eng_sample = engineer.transform(X_train)
    num_cols = X_eng_sample.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_eng_sample.select_dtypes(include=['object', 'string']).columns.tolist()

    preprocessor = build_preprocessing_pipeline(num_cols, cat_cols)

    # 3. Define Model Candidates
    candidates = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42, eval_metric='logloss')
    }

    results = []
    fitted_pipelines = {}

    # 4. Train & Evaluate Each Model Candidate Pipeline
    for name, clf in candidates.items():
        print(f"\nTraining pipeline for {name}...")
        full_pipeline = Pipeline([
            ('engineer', StudentFeatureEngineer()),
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])

        full_pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = full_pipeline

        # Predictions on holdout test set
        y_pred = full_pipeline.predict(X_test)
        y_proba = full_pipeline.predict_proba(X_test)[:, 1] if hasattr(full_pipeline, "predict_proba") else None

        metrics = compute_metrics(y_test, y_pred, y_proba, model_name=name)
        results.append(metrics)
        print(f"--> {name} Results: Accuracy={metrics['Accuracy']:.4f}, Precision={metrics['Precision']:.4f}, Recall={metrics['Recall']:.4f}, F1={metrics['F1-Score']:.4f}, ROC-AUC={metrics['ROC-AUC']:.4f}")

    # 5. Model Comparison Dataframe
    comparison_df = pd.DataFrame(results)
    print("\n=== FINAL MODEL COMPARISON BENCHMARK ===")
    print(comparison_df.to_string(index=False))

    # Save comparison CSV
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(f"{reports_dir}/figures", exist_ok=True)
    comparison_path = os.path.join(reports_dir, 'model_comparison.csv')
    comparison_df.to_csv(comparison_path, index=False)

    # Generate Comparison Plots
    plot_model_comparison(comparison_df)
    plot_roc_curves(fitted_pipelines, X_test, y_test)

    # 6. Identify & Export Best Performing Model (by F1-Score & ROC-AUC)
    best_row = comparison_df.sort_values(by=['F1-Score', 'ROC-AUC'], ascending=False).iloc[0]
    best_model_name = best_row['Model']
    best_pipeline = fitted_pipelines[best_model_name]

    print(f"\n🏆 WINNING MODEL: {best_model_name} (F1-Score: {best_row['F1-Score']:.4f}, ROC-AUC: {best_row['ROC-AUC']:.4f})")

    # 7. Serialize Best Model Artifact & Metadata
    os.makedirs(artifacts_dir, exist_ok=True)
    model_artifact_path = os.path.join(artifacts_dir, 'student_pipeline_v1.pkl')
    metadata_path = os.path.join(artifacts_dir, 'model_metadata.json')

    joblib.dump(best_pipeline, model_artifact_path)

    metadata = {
        "model_name": best_model_name,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "metrics": best_row.to_dict(),
        "all_benchmarks": comparison_df.to_dict(orient='records'),
        "num_features": num_cols,
        "cat_features": cat_cols
    }

    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)

    print(f"[SUCCESS] Best Pipeline saved to: {model_artifact_path}")
    print(f"[SUCCESS] Model Metadata saved to: {metadata_path}")

    return comparison_df, best_model_name


if __name__ == '__main__':
    train_and_compare_models()
