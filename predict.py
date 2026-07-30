"""Interactive & CLI Command-Line Prediction Script for Student Performance Prediction.

Loads serialized joblib pipeline artifact (models/student_pipeline_v1.pkl),
accepts student attributes via command-line arguments or interactive terminal prompts,
and outputs Pass/Fail prediction and probability score.
"""

import sys
import argparse
import joblib
import pandas as pd


def get_default_student_dict():
    """Returns a baseline template dictionary of default student attributes."""
    return {
        'school': 'GP',
        'sex': 'F',
        'age': 17,
        'address': 'U',
        'famsize': 'GT3',
        'Pstatus': 'T',
        'Medu': 3,
        'Fedu': 3,
        'Mjob': 'other',
        'Fjob': 'other',
        'reason': 'course',
        'guardian': 'mother',
        'traveltime': 1,
        'studytime': 2,
        'failures': 0,
        'schoolsup': 'no',
        'famsup': 'yes',
        'paid': 'no',
        'activities': 'yes',
        'nursery': 'yes',
        'higher': 'yes',
        'internet': 'yes',
        'romantic': 'no',
        'famrel': 4,
        'freetime': 3,
        'goout': 3,
        'Dalc': 1,
        'Walc': 1,
        'health': 5,
        'absences': 4,
        'G1': 10,
        'G2': 10
    }


def prompt_user_input():
    """Prompts the user interactively in the terminal for key student performance indicators."""
    print("=================================================================")
    print("   STUDENT PERFORMANCE PREDICTION SYSTEM (INTERACTIVE PROMPT)    ")
    print("=================================================================\n")

    student = get_default_student_dict()

    try:
        g1_str = input("Enter 1st Period Grade (G1, 0-20) [Default: 10]: ").strip()
        if g1_str:
            student['G1'] = float(g1_str)

        g2_str = input("Enter 2nd Period Grade (G2, 0-20) [Default: 10]: ").strip()
        if g2_str:
            student['G2'] = float(g2_str)

        failures_str = input("Enter Past Class Failures (0-4) [Default: 0]: ").strip()
        if failures_str:
            student['failures'] = int(failures_str)

        absences_str = input("Enter Total School Absences (0-93) [Default: 4]: ").strip()
        if absences_str:
            student['absences'] = int(absences_str)

        studytime_str = input("Enter Weekly Study Time (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h) [Default: 2]: ").strip()
        if studytime_str:
            student['studytime'] = int(studytime_str)

        schoolsup_str = input("Extra Educational Support (yes/no) [Default: no]: ").strip().lower()
        if schoolsup_str in ['yes', 'no']:
            student['schoolsup'] = schoolsup_str

        higher_str = input("Wants to pursue Higher Education (yes/no) [Default: yes]: ").strip().lower()
        if higher_str in ['yes', 'no']:
            student['higher'] = higher_str

        internet_str = input("Home Internet Access (yes/no) [Default: yes]: ").strip().lower()
        if internet_str in ['yes', 'no']:
            student['internet'] = internet_str

    except Exception as e:
        print(f"\n[WARNING] Invalid input detected ({e}). Using default fallback values.")

    return student


def predict_student_performance(student_dict: dict, model_path: str = 'models/student_pipeline_v1.pkl'):
    """Loads joblib model artifact and predicts Pass/Fail status for given student features."""
    try:
        pipeline = joblib.load(model_path)
    except FileNotFoundError:
        print(f"[ERROR] Model artifact '{model_path}' not found! Run 'python -m src.models.tune' first.")
        sys.exit(1)

    df_input = pd.DataFrame([student_dict])

    prediction = pipeline.predict(df_input)[0]
    probabilities = pipeline.predict_proba(df_input)[0]
    pass_prob = probabilities[1] * 100
    fail_prob = probabilities[0] * 100

    print("\n=================================================================")
    print("                    PREDICTION RESULTS MATRIX                    ")
    print("=================================================================")
    print(f"  • Student Profile Summary:")
    print(f"    - G1 Score: {student_dict['G1']} / 20")
    print(f"    - G2 Score: {student_dict['G2']} / 20")
    print(f"    - Past Failures: {student_dict['failures']}")
    print(f"    - Absences: {student_dict['absences']} days")
    print(f"    - Study Time Category: {student_dict['studytime']}")
    print(f"    - Higher Education Intent: {student_dict['higher']}")

    print("\n-----------------------------------------------------------------")
    if prediction == 1:
        print("  🎉 PREDICTION OUTCOME:  [ PASS ]")
        print(f"  • Pass Confidence Probability:  {pass_prob:.2f}%")
        print(f"  • Risk of Failure:              {fail_prob:.2f}%")
        print("  • Academic Status:              On track for successful course completion.")
    else:
        print("  ⚠️ PREDICTION OUTCOME:  [ AT RISK OF FAIL ]")
        print(f"  • Failure Probability:         {fail_prob:.2f}%")
        print(f"  • Pass Probability:            {pass_prob:.2f}%")
        print("  • Academic Status:              HIGH RISK! Recommend early tutoring intervention.")
    print("=================================================================\n")

    return prediction, pass_prob


def main():
    parser = argparse.ArgumentParser(description="Predict Student Performance (Pass / Fail)")
    parser.add_argument('--g1', type=float, help='1st Period Grade (0-20)')
    parser.add_argument('--g2', type=float, help='2nd Period Grade (0-20)')
    parser.add_argument('--failures', type=int, help='Past Class Failures (0-4)')
    parser.add_argument('--absences', type=int, help='Total Absences (0-93)')
    parser.add_argument('--studytime', type=int, help='Weekly Study Time (1-4)')
    parser.add_argument('--higher', type=str, choices=['yes', 'no'], help='Wants higher education')
    parser.add_argument('--interactive', action='store_true', help='Force interactive prompt mode')

    args = parser.parse_args()

    # Determine if CLI arguments were passed or if interactive mode is requested
    has_cli_args = any([args.g1 is not None, args.g2 is not None, args.failures is not None, args.absences is not None])

    if args.interactive or not has_cli_args:
        student_data = prompt_user_input()
    else:
        student_data = get_default_student_dict()
        if args.g1 is not None:
            student_data['G1'] = args.g1
        if args.g2 is not None:
            student_data['G2'] = args.g2
        if args.failures is not None:
            student_data['failures'] = args.failures
        if args.absences is not None:
            student_data['absences'] = args.absences
        if args.studytime is not None:
            student_data['studytime'] = args.studytime
        if args.higher is not None:
            student_data['higher'] = args.higher

    predict_student_performance(student_data)


if __name__ == '__main__':
    main()
