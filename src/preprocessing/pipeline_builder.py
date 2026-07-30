"""Preprocessing pipeline factory for Student Performance Prediction.

Encapsulates feature engineering, missing value imputation, categorical encoding,
and feature scaling inside reusable scikit-learn Transformers and ColumnTransformers.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline


class StudentFeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom Scikit-Learn Transformer for domain-specific feature engineering."""

    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # 1. Period grade performance average
        if 'G1' in X.columns and 'G2' in X.columns:
            X['period_grade_avg'] = (X['G1'] + X['G2']) / 2.0
            # 2. Grade improvement momentum
            X['grade_improvement'] = X['G2'] - X['G1']
            # 3. Grade volatility / consistency
            X['grade_consistency'] = (X['G2'] - X['G1']).abs()

        # 4. Total alcohol consumption index
        if 'Dalc' in X.columns and 'Walc' in X.columns:
            X['alcohol_index'] = X['Dalc'] + X['Walc']

        # 5. Combined Parents' Education Level
        if 'Medu' in X.columns and 'Fedu' in X.columns:
            X['parent_edu_avg'] = (X['Medu'] + X['Fedu']) / 2.0

        # 6. Social Life Intensity Index
        if 'goout' in X.columns and 'freetime' in X.columns:
            X['social_life_index'] = (X['goout'] + X['freetime']) / 2.0

        # 7. Study Effort vs Absence Ratio
        if 'studytime' in X.columns and 'absences' in X.columns:
            X['study_to_absence_ratio'] = (X['studytime'] + 1.0) / (X['absences'] + 1.0)

        # 8. Structural Academic Risk Index
        if 'absences' in X.columns and 'failures' in X.columns:
            X['academic_risk'] = X['failures'] * 2.0 + (X['absences'] > 10).astype(float)

        return X


def build_preprocessing_pipeline(num_cols: list, cat_cols: list) -> ColumnTransformer:
    """Builds a scikit-learn ColumnTransformer for numerical and categorical features.

    Args:
        num_cols: List of numerical column names.
        cat_cols: List of categorical column names.

    Returns:
        ColumnTransformer object ready for fit/transform.
    """
    # Numerical Pipeline: Impute missing values with median, then scale
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Categorical Pipeline: Impute missing values with mode, then OneHotEncode
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, num_cols),
            ('cat', cat_pipeline, cat_cols)
        ],
        remainder='drop'
    )

    return preprocessor
