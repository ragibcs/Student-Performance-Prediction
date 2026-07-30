"""Data processing script for Student Performance Prediction.

Applies feature engineering, imputation, encoding, and scaling,
then saves the cleaned and transformed datasets to data/processed/.
"""

import os
import pandas as pd
import numpy as np
from src.preprocessing.pipeline_builder import StudentFeatureEngineer, build_preprocessing_pipeline


def process_dataset(raw_path: str = 'data/raw/student-mat.csv',
                    output_dir: str = 'data/processed'):
    """Processes raw student dataset and saves engineered and transformed outputs."""
    print(f"Loading raw dataset from {raw_path}...")
    df = pd.read_csv(raw_path, sep=';')

    # 1. Target Definition (Pass = 1 if G3 >= 10, else Fail = 0)
    df['passed'] = (df['G3'] >= 10).astype(int)

    # 2. Feature Engineering
    engineer = StudentFeatureEngineer()
    df_engineered = engineer.transform(df)

    # Separate target from features
    y = df_engineered['passed']
    X = df_engineered.drop(columns=['G3', 'passed'])

    # Categorize columns safely for pandas 2 and 3
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'string']).columns.tolist()

    print(f"Numerical Features ({len(num_cols)}): {num_cols}")
    print(f"Categorical Features ({len(cat_cols)}): {cat_cols}")

    # 3. Fit & Transform via Scikit-Learn Preprocessing Pipeline
    pipeline = build_preprocessing_pipeline(num_cols, cat_cols)
    X_transformed = pipeline.fit_transform(X)

    # Extract feature names after OneHotEncoding
    ohe_feature_names = pipeline.named_transformers_['cat'].named_steps['encoder'].get_feature_names_out(cat_cols)
    all_feature_names = num_cols + list(ohe_feature_names)

    # Convert transformed numpy matrix back to pandas DataFrame
    df_processed = pd.DataFrame(X_transformed, columns=all_feature_names)
    df_processed['target_passed'] = y.values

    # 4. Save Processed Datasets
    os.makedirs(output_dir, exist_ok=True)

    # Save engineered feature dataset (unscaled, for human inspection & EDA)
    engineered_path = os.path.join(output_dir, 'student_features.csv')
    df_engineered.to_csv(engineered_path, index=False)

    # Save transformed matrix dataset (encoded, scaled, ready for ML algorithms)
    processed_path = os.path.join(output_dir, 'cleaned_data.csv')
    df_processed.to_csv(processed_path, index=False)

    print(f"\n[SUCCESS] Feature Engineering & Pipeline Transformation Complete!")
    print(f"Saved Engineered Dataset: {engineered_path} (Shape: {df_engineered.shape})")
    print(f"Saved Transformed Dataset:  {processed_path} (Shape: {df_processed.shape})")

    return df_processed


if __name__ == '__main__':
    process_dataset()
