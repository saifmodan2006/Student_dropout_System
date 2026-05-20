from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

DEMO_DATA_PATH = RAW_DATA_DIR / "demo_students.csv"
SCORED_DATA_PATH = PROCESSED_DATA_DIR / "demo_students_scored.csv"
TEMPLATE_PATH = DATA_DIR / "batch_upload_template.csv"
MODEL_PATH = MODELS_DIR / "dropout_pipeline.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / "feature_importance.csv"
HOLDOUT_PREDICTIONS_PATH = REPORTS_DIR / "holdout_predictions.csv"
SEGMENT_REPORT_PATH = REPORTS_DIR / "segment_risk_summary.csv"

RANDOM_STATE = 42
TARGET_COLUMN = "dropout"
ID_COLUMN = "student_id"

NUMERIC_COLUMNS = [
    "age",
    "attendance_pct",
    "absences_term",
    "math_score",
    "reading_score",
    "science_score",
    "study_hours_week",
    "behavior_incidents",
    "parent_engagement_score",
    "socioeconomic_stress_index",
    "peer_risk_score",
    "counseling_sessions",
    "prior_year_failures",
    "commute_distance_km",
]

CATEGORICAL_COLUMNS = [
    "grade_level",
    "gender",
    "district",
    "internet_access",
    "extracurricular_participation",
    "lunch_support",
    "guardian_education",
    "school_support_program",
    "health_issue_flag",
    "working_part_time",
    "transfer_student",
]

FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
