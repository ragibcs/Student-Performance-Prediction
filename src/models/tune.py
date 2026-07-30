"""GridSearchCV Hyperparameter Optimization for Student Performance Prediction.

Performs 5-fold cross-validated grid search over candidate models to find optimal hyperparameter configurations.
"""

import os
import json
import joblib
import warnings
import pandas as pd
import numpy as np
from datetime import datetime, timezone

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.pipeline import Pipeline
from src.preprocessing.pipeline_builder import StudentFeatureEngineer, build_preprocessing_pipeline
from src.models.evaluate import compute_metrics, plot_model_comparison, plot_roc_curves

# Suppress minor sklearn deprecation warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)


def tune_hyperparameters(raw_data_path: str = 'data/raw/student-mat.csv',
                         artifacts_dir: str = 'models',
                         reports_dir: str = 'reports'):
    """Executes GridSearchCV tuning across model pipelines."""
    print("=== STARTING GRIDSEARCHCV HYPERPARAMETER TUNING ===")

    # 1. Load Data & Train/Test Split
    df = pd.read_csv(raw_data_path, sep=';')
    df['passed'] = (df['G3'] >= 10).astype(int)

    y = df['passed']
    X = df.drop(columns=['G3', 'passed'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    engineer = StudentFeatureEngineer()
    X_eng_sample = engineer.transform(X_train)
    num_cols = X_eng_sample.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_eng_sample.select_dtypes(include=['object', 'string']).columns.tolist()

    preprocessor = build_preprocessing_pipeline(num_cols, cat_cols)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 2. Define Model Pipelines & Parameter Grids
    tuning_configs = {
        'Logistic Regression': {
            'pipeline': Pipeline([
                ('engineer', StudentFeatureEngineer()),
                ('preprocessor', preprocessor),
                ('classifier', LogisticRegression(max_iter=1000, random_state=42))
            ]),
            'param_grid': {
                'classifier__C': [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
                'classifier__solver': ['liblinear', 'lbfgs']
            }
        },
        'Random Forest': {
            'pipeline': Pipeline([
                ('engineer', StudentFeatureEngineer()),
                ('preprocessor', preprocessor),
                ('classifier', RandomForestClassifier(random_state=42))
            ]),
            'param_grid': {
                'classifier__n_estimators': [100, 200, 300],
                'classifier__max_depth': [4, 6, 8, 12, None],
                'classifier__min_samples_split': [2, 5, 10],
                'classifier__min_samples_leaf': [1, 2, 4]
            }
        },
        'XGBoost': {
            'pipeline': Pipeline([
                ('engineer', StudentFeatureEngineer()),
                ('preprocessor', preprocessor),
                ('classifier', XGBClassifier(random_state=42, eval_metric='logloss'))
            ]),
            'param_grid': {
                'classifier__n_estimators': [100, 200],
                'classifier__max_depth': [3, 4, 6],
                'classifier__learning_rate': [0.01, 0.05, 0.1, 0.2],
                'classifier__subsample': [0.7, 0.8, 1.0]
            }
        }
    }

    best_tuned_pipelines = {}
    best_params_dict = {}
    results = []

    # 3. Execute GridSearchCV for Each Model
    for name, config in tuning_configs.items():
        print(f"\n[TUNING] Running 5-Fold GridSearchCV for {name}...")
        grid = GridSearchCV(
            estimator=config['pipeline'],
            param_grid=config['param_grid'],
            cv=cv,
            scoring='f1',
            n_jobs=-1,
            verbose=0
        )
        grid.fit(X_train, y_train)

        best_pipeline = grid.best_estimator_
        best_tuned_pipelines[name] = best_pipeline
        best_params_dict[name] = grid.best_params_

        print(f"--> Optimal Parameters for {name}:")
        for k, v in grid.best_params_.items():
            print(f"    {k}: {v}")
        print(f"--> Best 5-Fold Cross-Validation F1-Score: {grid.best_score_:.4f}")

        # Evaluate on Holdout Test Set
        y_pred = best_pipeline.predict(X_test)
        y_proba = best_pipeline.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_proba, model_name=f"{name} (Tuned)")
        results.append(metrics)
        print(f"--> Holdout Test Results: Accuracy={metrics['Accuracy']:.4f}, Precision={metrics['Precision']:.4f}, Recall={metrics['Recall']:.4f}, F1={metrics['F1-Score']:.4f}, ROC-AUC={metrics['ROC-AUC']:.4f}")

    # 4. Model Comparison
    comparison_df = pd.DataFrame(results)
    print("\n=== TUNED MODELS BENCHMARK COMPARISON ===")
    print(comparison_df.to_string(index=False))

    # Save Tuned Comparison CSV & Plots
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(f"{reports_dir}/figures", exist_ok=True)
    comparison_df.to_csv(os.path.join(reports_dir, 'model_tuned_comparison.csv'), index=False)

    plot_model_comparison(comparison_df, save_path='reports/figures/08_tuned_model_comparison_bar.png')
    plot_roc_curves(best_tuned_pipelines, X_test, y_test, save_path='reports/figures/09_tuned_roc_curves.png')

    # 5. Export Absolute Winner
    best_row = comparison_df.sort_values(by=['F1-Score', 'ROC-AUC'], ascending=False).iloc[0]
    winning_model_label = best_row['Model']
    clean_model_name = winning_model_label.replace(' (Tuned)', '')
    winner_pipeline = best_tuned_pipelines[clean_model_name]

    os.makedirs(artifacts_dir, exist_ok=True)
    model_artifact_path = os.path.join(artifacts_dir, 'student_pipeline_v1.pkl')
    metadata_path = os.path.join(artifacts_dir, 'model_metadata.json')

    joblib.dump(winner_pipeline, model_artifact_path)

    metadata = {
        "model_name": clean_model_name,
        "tuning_status": "GridSearchCV Optimized",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "best_hyperparameters": best_params_dict[clean_model_name],
        "test_metrics": best_row.to_dict(),
        "all_tuned_benchmarks": comparison_df.to_dict(orient='records')
    }

    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)

    print(f"\n🏆 WINNING TUNED MODEL: {winning_model_label}")
    print(f"[SUCCESS] Exported Tuned Pipeline to: {model_artifact_path}")
    print(f"[SUCCESS] Exported Metadata to: {metadata_path}")

    return comparison_df, best_params_dict


if __name__ == '__main__':
    tune_hyperparameters()
