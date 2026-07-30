# 🎓 Student Performance Prediction (Pass/Fail Classification)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

An end-to-end, production-grade Machine Learning pipeline and Streamlit web application designed to predict whether a student will **Pass** ($\text{Grade} \ge 10$) or **Fail** ($\text{Grade} < 10$) based on academic history, study habits, social behaviors, and demographic attributes.

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [Dataset Details](#-dataset-details)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Model Training & Evaluation](#-model-training--evaluation)
- [Prediction](#-prediction)
- [Screenshots & Visualizations](#-screenshots--visualizations)
- [Docker Container Deployment](#-docker-container-deployment)
- [Unit Testing](#-unit-testing)
- [License](#-license)

---

## 📌 Project Overview
Early detection of students at risk of academic failure empowers educational administrators and academic advisors to trigger early intervention and provide dedicated tutoring support.

This project delivers a complete Machine Learning lifecycle:
- **Leakage-Free Preprocessing**: Custom domain feature engineering (`StudentFeatureEngineer`) embedded inside a `scikit-learn` `ColumnTransformer`.
- **Model Benchmark & Hyperparameter Tuning**: Systematic tuning of Candidate Models (Logistic Regression, Decision Tree, Random Forest, XGBoost) using `GridSearchCV` with 5-Fold Stratified Cross-Validation.
- **Top Metrics**: Winning tuned XGBoost model achieves **91.14% Accuracy**, **0.9307 F1-Score**, and **0.9448 ROC-AUC**.
- **User Interfaces**: Interactive CLI (`predict.py`) and a production Streamlit Web Dashboard (`app/main.py`).
- **Containerization**: Fully containerized using `Docker` and `docker-compose`.

---

## 📊 Dataset Details

The system uses the benchmark **[UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance)** (Cortez and Silva, 2008).

- **Raw Size**: 395 student records $\times$ 33 original attributes.
- **Target Feature**: Binary classification label `passed` derived from final grade $G3$:
  - **Pass (1)**: $G3 \ge 10$ ($67.09\%$ share)
  - **Fail (0)**: $G3 < 10$ ($32.91\%$ share)
- **Engineered Domain Features**:
  - `period_grade_avg`: Composite average of prior period marks $\frac{G1 + G2}{2}$.
  - `grade_improvement`: Performance trend momentum $G2 - G1$.
  - `academic_risk`: Weighted risk score combining past failures and chronic absences ($\text{failures} \times 2 + \mathbb{I}(\text{absences} > 10)$).
  - `alcohol_index`: Total alcohol consumption score ($Dalc + Walc$).
  - `parent_edu_avg`: Combined parents' education level $\frac{Medu + Fedu}{2}$.

---

## 🏗 Project Structure

```text
Student-Performance-Prediction/
├── .gitignore               # Git exclusion rules
├── Dockerfile               # Production Docker container specification
├── docker-compose.yml       # Docker Compose service orchestration
├── README.md                # Project documentation
├── requirements.txt         # Python package dependencies
├── predict.py               # Interactive & CLI prediction script
├── app/
│   └── main.py              # Streamlit web application dashboard
├── data/
│   ├── raw/                 # Raw UCI dataset (student-mat.csv)
│   └── processed/           # Transformed datasets (cleaned_data.csv)
├── models/
│   ├── student_pipeline_v1.pkl # Serialized joblib pipeline artifact
│   └── model_metadata.json  # Metadata & hyperparameter manifest
├── reports/
│   ├── model_comparison.csv # Model benchmark metrics summary
│   └── figures/             # High-resolution EDA and evaluation plots
├── src/                     # Modular Python source package
│   ├── data/
│   │   └── process_data.py  # Data processing workflow
│   ├── preprocessing/
│   │   └── pipeline_builder.py # Scikit-learn ColumnTransformer factory
│   ├── models/
│   │   ├── train.py         # Baseline candidate training
│   │   ├── tune.py          # GridSearchCV tuning workflow
│   │   ├── evaluate.py      # Metric computation & plotting
│   │   └── evaluate_final.py# Final evaluation report generator
│   └── utils/
│       └── logger.py        # Logging utility
└── tests/                   # Pytest test suite
    ├── test_preprocessing.py # Preprocessing pipeline unit tests
    └── test_inference.py    # Model loading & inference unit tests
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.10 or higher
- Git
- Docker (Optional, for containerized deployment)

### 1. Clone Repository & Setup Virtual Environment
```bash
# Clone repository
git clone https://github.com/ragibcs/Student-Performance-Prediction.git
cd Student-Performance-Prediction

# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
# On Linux/macOS:
source .venv/bin/activate
# On Windows:
# .venv\Scripts\activate
```

### 2. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🚀 Usage

### Running the Web Dashboard (Streamlit)
Launch the interactive Streamlit application locally:
```bash
streamlit run app/main.py
```
Open `http://localhost:8501` in your web browser.

---

## 🏋️ Model Training & Evaluation

### 1. Execute Data Processing
```bash
python -m src.data.process_data
```

### 2. Run GridSearchCV Hyperparameter Tuning
Tune Candidate Models (Logistic Regression, Random Forest, XGBoost):
```bash
python -m src.models.tune
```

### 3. Generate Final Evaluation Report
Generate metrics, classification report, and ROC/Confusion Matrix charts:
```bash
python -m src.models.evaluate_final
```

### Tuned Performance Benchmark Comparison
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Optimal Hyperparameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 🏆 **XGBoost (Tuned)** | **91.14%** | **97.92%** | **88.68%** | **0.9307** | **0.9448** | `n_estimators=200`, `max_depth=4`, `learning_rate=0.05` |
| 📈 **Logistic Regression** | **89.87%** | **95.92%** | **88.68%** | **0.9216** | **0.9579** | `C=0.1`, `solver='liblinear'` |
| 🌲 **Random Forest** | **87.34%** | **95.74%** | **84.91%** | **0.9000** | **0.9514** | `n_estimators=100`, `max_depth=8`, `min_samples_leaf=4` |

---

## 🔮 Prediction

### Command Line Interface (`predict.py`)

#### A. Evaluate High-Performing Student:
```bash
python predict.py --g1 15 --g2 16 --absences 2 --failures 0
```
*Output*:
```text
=================================================================
                    PREDICTION RESULTS MATRIX                    
=================================================================
  🎉 PREDICTION OUTCOME:  [ PASS ]
  • Pass Confidence Probability:  99.59%
  • Risk of Failure:              0.41%
  • Academic Status:              On track for successful course completion.
=================================================================
```

#### B. Evaluate At-Risk Student:
```bash
python predict.py --g1 5 --g2 4 --absences 18 --failures 2
```
*Output*:
```text
=================================================================
                    PREDICTION RESULTS MATRIX                    
=================================================================
  ⚠️ PREDICTION OUTCOME:  [ AT RISK OF FAIL ]
  • Failure Probability:         99.61%
  • Pass Probability:            0.39%
  • Academic Status:              HIGH RISK! Recommend early tutoring intervention.
=================================================================
```

#### C. Interactive Terminal Mode:
```bash
python predict.py --interactive
```

---

## 🖼 Screenshots & Visualizations

All evaluation figures are generated and stored in `reports/figures/`:

| Visualization Title | Description | Image Preview |
| :--- | :--- | :---: |
| **Final Confusion Matrix** | 2x2 Heatmap showing 25 True Negatives, 47 True Positives, and minimal False Pass errors. | ![Final Confusion Matrix](reports/figures/10_confusion_matrix.png) |
| **ROC AUC Curve** | Receiver Operating Characteristic Curve achieving **AUC = 0.9448**. | ![ROC AUC Curve](reports/figures/11_final_roc_curve.png) |
| **Tuned Model Comparison** | Grouped bar chart comparing Accuracy, Precision, Recall, F1, and AUC. | ![Tuned Model Comparison](reports/figures/08_tuned_model_comparison_bar.png) |
| **Correlation Heatmap** | Feature correlations with target grade. | ![Correlation Heatmap](reports/figures/04_correlation_heatmap.png) |

---

## 🐳 Docker Container Deployment

Deploy the Streamlit web application using Docker Compose:

```bash
# Build image and start containerized application
docker compose up --build -d

# Verify container health status
docker ps

# Access application at http://localhost:8501
```

---

## 🧪 Unit Testing

Run the automated `pytest` test suite:
```bash
pytest tests/ -v
```

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
