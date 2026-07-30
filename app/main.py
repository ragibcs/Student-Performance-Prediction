"""Streamlit Web Application for Student Performance Prediction.

Interactive web dashboard for educational administrators to input student academic attributes,
visualize risk metrics, and receive real-time Pass/Fail predictions.
"""

import os
import sys

# Ensure project root directory and current working directory are in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in [project_root, os.getcwd(), "/app"]:
    if p not in sys.path and os.path.exists(p):
        sys.path.insert(0, p)

# Explicitly import custom transformer module so pickle/joblib unpickler finds 'src'
import src.preprocessing.pipeline_builder
from src.preprocessing.pipeline_builder import StudentFeatureEngineer

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# Configure Streamlit Page Layout
st.set_page_config(
    page_title="Student Performance Risk Assessor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #F3F4F6;
        padding: 1.2rem;
        border-radius: 10px;
        border-left: 5px solid #2563EB;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .pass-badge {
        background-color: #D1FAE5;
        color: #065F46;
        padding: 1rem;
        border-radius: 8px;
        font-size: 1.5rem;
        font-weight: bold;
        text-align: center;
        border: 2px solid #10B981;
    }
    .fail-badge {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 1rem;
        border-radius: 8px;
        font-size: 1.5rem;
        font-weight: bold;
        text-align: center;
        border: 2px solid #EF4444;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_trained_pipeline(model_path: str = "models/student_pipeline_v1.pkl"):
    """Loads and caches the trained joblib model pipeline."""
    if not os.path.isabs(model_path):
        model_path = os.path.join(project_root, model_path)

    if not os.path.exists(model_path):
        st.error(f"Model file '{model_path}' not found! Please run training script first.")
        st.stop()

    return joblib.load(model_path)


def main():
    # 1. Title Banner
    st.markdown('<div class="main-header">🎓 Student Performance Risk Assessor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Production ML System for Early Detection of Student Pass / Fail Risk</div>', unsafe_allow_html=True)

    # 2. Sidebar Form Controls
    st.sidebar.header("📋 Student Attribute Input Form")
    st.sidebar.markdown("---")

    with st.sidebar.form("student_input_form"):
        st.subheader("1. Demographic & Basic Profile")
        age = st.slider("Student Age", min_value=15, max_value=22, value=17, help="Student age in years")
        sex = st.selectbox("Gender", options=["F", "M"], format_func=lambda x: "Female" if x == "F" else "Male")
        address = st.selectbox("Home Address Type", options=["U", "R"], format_func=lambda x: "Urban" if x == "U" else "Rural")

        st.subheader("2. Academic Performance & Marks")
        g1 = st.slider("1st Period Grade (G1)", min_value=0, max_value=20, value=12, help="Score from 0 to 20")
        g2 = st.slider("2nd Period Grade (G2)", min_value=0, max_value=20, value=12, help="Score from 0 to 20")
        failures = st.number_input("Past Class Failures", min_value=0, max_value=4, value=0, help="Number of past class failures")

        st.subheader("3. Study Habits & Attendance")
        weekly_study_hours = st.slider("Weekly Study Hours", min_value=1, max_value=15, value=5, help="Total hours dedicated to studying weekly")
        absences = st.number_input("Total School Absences (Days)", min_value=0, max_value=93, value=4, help="Total class absences")

        st.subheader("4. Support & Extra Activities")
        schoolsup = st.selectbox("Extra School Educational Support", options=["yes", "no"])
        famsup = st.selectbox("Family Educational Support", options=["yes", "no"])
        paid = st.selectbox("Extra Paid Classes / Tutoring", options=["yes", "no"])
        activities = st.selectbox("Extra-Curricular Activities / Assignments", options=["yes", "no"])
        higher = st.selectbox("Wants to Pursue Higher Education", options=["yes", "no"])
        internet = st.selectbox("Home Internet Access", options=["yes", "no"])

        submit_btn = st.form_submit_button("🚀 Predict Student Outcome", use_container_width=True)

    # Convert weekly study hours to dataset categories (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h)
    if weekly_study_hours < 2:
        studytime_cat = 1
    elif weekly_study_hours <= 5:
        studytime_cat = 2
    elif weekly_study_hours <= 10:
        studytime_cat = 3
    else:
        studytime_cat = 4

    # Build student feature dict
    student_data = {
        'school': 'GP',
        'sex': sex,
        'age': age,
        'address': address,
        'famsize': 'GT3',
        'Pstatus': 'T',
        'Medu': 3,
        'Fedu': 3,
        'Mjob': 'other',
        'Fjob': 'other',
        'reason': 'course',
        'guardian': 'mother',
        'traveltime': 1,
        'studytime': studytime_cat,
        'failures': failures,
        'schoolsup': schoolsup,
        'famsup': famsup,
        'paid': paid,
        'activities': activities,
        'nursery': 'yes',
        'higher': higher,
        'internet': internet,
        'romantic': 'no',
        'famrel': 4,
        'freetime': 3,
        'goout': 3,
        'Dalc': 1,
        'Walc': 1,
        'health': 5,
        'absences': absences,
        'G1': g1,
        'G2': g2
    }

    # Load Model Pipeline
    pipeline = load_trained_pipeline()

    # 3. Main Display Dashboard
    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.subheader("📊 Performance Prediction & Risk Assessment")

        df_input = pd.DataFrame([student_data])
        prediction = pipeline.predict(df_input)[0]
        probabilities = pipeline.predict_proba(df_input)[0]

        pass_prob = probabilities[1] * 100
        fail_prob = probabilities[0] * 100

        # Outcome Badge
        if prediction == 1:
            st.markdown(f'<div class="pass-badge">🎉 PREDICTION: PASS ({pass_prob:.1f}% Confidence)</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="fail-badge">⚠️ PREDICTION: AT RISK OF FAIL ({fail_prob:.1f}% Risk)</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Metric Cards
        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1:
            st.metric(label="Pass Probability", value=f"{pass_prob:.1f}%")
        with m_col2:
            st.metric(label="Failure Probability", value=f"{fail_prob:.1f}%")
        with m_col3:
            st.metric(label="Academic Risk Level", value="LOW" if prediction == 1 else "HIGH")

        st.markdown("### Confidence Meter")
        st.progress(int(pass_prob))

    with col2:
        st.subheader("📈 Grade Progression Momentum")
        # Visualizing G1 -> G2 Trend
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.set_theme(style="whitegrid")
        terms = ["1st Period (G1)", "2nd Period (G2)"]
        scores = [g1, g2]

        color = "#10B981" if prediction == 1 else "#EF4444"
        ax.plot(terms, scores, marker='o', linewidth=3, markersize=10, color=color)
        ax.axhline(y=10, color='red', linestyle='--', label='Passing Benchmark (10/20)')
        ax.set_ylim(0, 20)
        ax.set_ylabel("Marks (0 - 20)")
        ax.set_title("Student Grade Evolution")
        ax.legend()

        for i, txt in enumerate(scores):
            ax.annotate(f"{txt}/20", (terms[i], scores[i] + 0.8), ha='center', fontweight='bold')

        st.pyplot(fig)
        plt.close()

    # 4. Actionable Recommendations Section
    st.markdown("---")
    st.subheader("💡 Recommended Action Plan for Academic Advisors")

    if prediction == 1:
        st.success("""
        **Positive Status**: Student displays strong indicators for course completion.
        - **Recommendation**: Maintain current study pace and encourage enrollment in higher education preparation programs.
        """)
    else:
        st.error("""
        **High-Risk Warning**: Student is predicted to be at risk of course failure.
        - **Intervention Steps**:
          1. **Mandatory Tutoring**: Assign one-on-one academic tutoring focus for low prior marks ($G1/G2$).
          2. **Attendance Review**: Flag student for attendance tracking if absences exceed 5 days.
          3. **Study Habit Improvement**: Recommend increasing weekly study time to at least 5 hours per week.
        """)


if __name__ == '__main__':
    main()
