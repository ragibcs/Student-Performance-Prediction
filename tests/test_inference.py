"""Unit tests for model loading, pipeline inference, and Pass/Fail prediction logic."""

import os
import pytest
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline


MODEL_PATH = 'models/student_pipeline_v1.pkl'


@pytest.fixture
def loaded_pipeline():
    """Fixture that loads the serialized model pipeline."""
    assert os.path.exists(MODEL_PATH), f"Model artifact '{MODEL_PATH}' missing! Run model training first."
    pipeline = joblib.load(MODEL_PATH)
    return pipeline


@pytest.fixture
def high_performing_student():
    """Provides a sample high-performing student DataFrame."""
    return pd.DataFrame([{
        'school': 'GP', 'sex': 'F', 'age': 17, 'address': 'U',
        'famsize': 'GT3', 'Pstatus': 'T', 'Medu': 4, 'Fedu': 4,
        'Mjob': 'health', 'Fjob': 'teacher', 'reason': 'reputation',
        'guardian': 'mother', 'traveltime': 1, 'studytime': 3,
        'failures': 0, 'schoolsup': 'no', 'famsup': 'yes', 'paid': 'no',
        'activities': 'yes', 'nursery': 'yes', 'higher': 'yes',
        'internet': 'yes', 'romantic': 'no', 'famrel': 5, 'freetime': 3,
        'goout': 2, 'Dalc': 1, 'Walc': 1, 'health': 5, 'absences': 2,
        'G1': 16, 'G2': 17
    }])


@pytest.fixture
def at_risk_failing_student():
    """Provides a sample high-risk failing student DataFrame."""
    return pd.DataFrame([{
        'school': 'GP', 'sex': 'M', 'age': 18, 'address': 'R',
        'famsize': 'GT3', 'Pstatus': 'A', 'Medu': 1, 'Fedu': 1,
        'Mjob': 'at_home', 'Fjob': 'other', 'reason': 'other',
        'guardian': 'other', 'traveltime': 3, 'studytime': 1,
        'failures': 3, 'schoolsup': 'no', 'famsup': 'no', 'paid': 'no',
        'activities': 'no', 'nursery': 'no', 'higher': 'no',
        'internet': 'no', 'romantic': 'yes', 'famrel': 2, 'freetime': 4,
        'goout': 5, 'Dalc': 3, 'Walc': 4, 'health': 2, 'absences': 22,
        'G1': 4, 'G2': 5
    }])


def test_model_loading(loaded_pipeline):
    """Tests that the serialized model artifact loads correctly as a Scikit-Learn Pipeline."""
    assert loaded_pipeline is not None
    assert isinstance(loaded_pipeline, Pipeline)
    assert hasattr(loaded_pipeline, 'predict')
    assert hasattr(loaded_pipeline, 'predict_proba')


def test_prediction_output_shape_and_type(loaded_pipeline, high_performing_student):
    """Tests that pipeline prediction yields valid binary outcomes (0 or 1)."""
    prediction = loaded_pipeline.predict(high_performing_student)
    assert isinstance(prediction, np.ndarray)
    assert len(prediction) == 1
    assert prediction[0] in [0, 1]


def test_prediction_probabilities_validity(loaded_pipeline, high_performing_student):
    """Tests that predict_proba returns valid probabilities summing to 1.0."""
    probabilities = loaded_pipeline.predict_proba(high_performing_student)
    assert isinstance(probabilities, np.ndarray)
    assert probabilities.shape == (1, 2)
    assert 0.0 <= probabilities[0][0] <= 1.0
    assert 0.0 <= probabilities[0][1] <= 1.0
    assert pytest.approx(probabilities[0].sum(), 0.0001) == 1.0


def test_passing_student_prediction(loaded_pipeline, high_performing_student):
    """Tests that a student with high prior marks and good study habits is predicted to PASS (1)."""
    pred = loaded_pipeline.predict(high_performing_student)[0]
    pass_prob = loaded_pipeline.predict_proba(high_performing_student)[0][1]

    assert pred == 1, f"Expected PASS (1), but got FAIL ({pred})"
    assert pass_prob > 0.70, f"Expected high pass probability (>70%), but got {pass_prob * 100:.2f}%"


def test_failing_student_prediction(loaded_pipeline, at_risk_failing_student):
    """Tests that a student with past failures, low marks, and high absences is predicted to FAIL (0)."""
    pred = loaded_pipeline.predict(at_risk_failing_student)[0]
    fail_prob = loaded_pipeline.predict_proba(at_risk_failing_student)[0][0]

    assert pred == 0, f"Expected FAIL (0), but got PASS ({pred})"
    assert fail_prob > 0.70, f"Expected high fail probability (>70%), but got {fail_prob * 100:.2f}%"
