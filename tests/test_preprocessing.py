"""Unit tests for student performance preprocessing pipeline."""

import pytest
import pandas as pd
import numpy as np
from src.preprocessing.pipeline_builder import StudentFeatureEngineer, build_preprocessing_pipeline


@pytest.fixture
def sample_raw_df():
    """Provides a sample multi-row un-processed student DataFrame fixture."""
    return pd.DataFrame([
        {
            'school': 'GP', 'sex': 'F', 'age': 17, 'address': 'U', 'famsize': 'GT3',
            'Pstatus': 'T', 'Medu': 4, 'Fedu': 3, 'Mjob': 'health', 'Fjob': 'other',
            'reason': 'reputation', 'guardian': 'mother', 'traveltime': 1, 'studytime': 3,
            'failures': 1, 'schoolsup': 'no', 'famsup': 'yes', 'paid': 'no',
            'activities': 'yes', 'nursery': 'yes', 'higher': 'yes', 'internet': 'yes',
            'romantic': 'no', 'famrel': 4, 'freetime': 3, 'goout': 2, 'Dalc': 1,
            'Walc': 2, 'health': 5, 'absences': 12, 'G1': 8, 'G2': 10
        },
        {
            'school': 'MS', 'sex': 'M', 'age': 18, 'address': 'R', 'famsize': 'LE3',
            'Pstatus': 'A', 'Medu': 1, 'Fedu': 1, 'Mjob': 'at_home', 'Fjob': 'teacher',
            'reason': 'other', 'guardian': 'father', 'traveltime': 2, 'studytime': 1,
            'failures': 0, 'schoolsup': 'yes', 'famsup': 'no', 'paid': 'yes',
            'activities': 'no', 'nursery': 'no', 'higher': 'no', 'internet': 'no',
            'romantic': 'yes', 'famrel': 2, 'freetime': 4, 'goout': 5, 'Dalc': 2,
            'Walc': 3, 'health': 2, 'absences': 2, 'G1': 14, 'G2': 15
        }
    ])


def test_student_feature_engineer(sample_raw_df):
    """Tests that StudentFeatureEngineer generates expected domain features."""
    engineer = StudentFeatureEngineer()
    transformed_df = engineer.transform(sample_raw_df)

    # Assert new features exist
    assert 'period_grade_avg' in transformed_df.columns
    assert 'grade_improvement' in transformed_df.columns
    assert 'alcohol_index' in transformed_df.columns
    assert 'academic_risk' in transformed_df.columns
    assert 'parent_edu_avg' in transformed_df.columns

    # Assert correct math calculations for first row
    assert transformed_df['period_grade_avg'].iloc[0] == (8 + 10) / 2.0  # 9.0
    assert transformed_df['grade_improvement'].iloc[0] == 10 - 8        # 2.0
    assert transformed_df['alcohol_index'].iloc[0] == 1 + 2             # 3.0
    assert transformed_df['parent_edu_avg'].iloc[0] == (4 + 3) / 2.0      # 3.5
    assert transformed_df['academic_risk'].iloc[0] == 1 * 2.0 + 1.0       # 3.0 (failures*2 + (absences>10))


def test_build_preprocessing_pipeline(sample_raw_df):
    """Tests fit and transform of scikit-learn ColumnTransformer preprocessor."""
    engineer = StudentFeatureEngineer()
    df_eng = engineer.transform(sample_raw_df)

    num_cols = df_eng.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df_eng.select_dtypes(include=['object', 'string']).columns.tolist()

    preprocessor = build_preprocessing_pipeline(num_cols, cat_cols)
    transformed_matrix = preprocessor.fit_transform(df_eng)

    # Assert transformed matrix is numpy array with zero NaNs
    assert isinstance(transformed_matrix, np.ndarray)
    assert not np.isnan(transformed_matrix).any()
    assert transformed_matrix.shape[0] == 2
    assert transformed_matrix.shape[1] > len(num_cols)  # Includes one-hot encoded categories
