# Student Dropout Prediction System

An end-to-end early warning system that predicts student dropout risk from attendance, academic, and socioeconomic signals. The project includes demo data generation, XGBoost model training, batch and individual scoring, intervention recommendations, and a Streamlit dashboard.

## What this project does

- Generates a realistic demo dataset of student records
- Trains an XGBoost classifier with preprocessing for mixed numeric and categorical data
- Scores students with dropout probability, risk band, and intervention flag
- Explains risk with human-readable factors and recommended actions
- Supports individual prediction and batch CSV uploads in Streamlit
- Exports model metrics, feature importance, holdout predictions, and intervention queues

## Tech stack

- Python
- Pandas
- XGBoost
- scikit-learn
- Streamlit
- Altair

## Quick start

### Option 1: one-command Windows setup

```powershell
.\run_project.ps1
```

### Option 2: manual setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\train_model.py --regenerate-data
streamlit run app.py
```

## Generated artifacts

- `data/raw/demo_students.csv`
- `data/processed/demo_students_scored.csv`
- `data/batch_upload_template.csv`
- `models/dropout_pipeline.joblib`
- `reports/metrics.json`
- `reports/feature_importance.csv`
- `reports/holdout_predictions.csv`
- `reports/segment_risk_summary.csv`

## Resume bullet

Built an early-warning system to predict student dropout risk from attendance, grades, and socioeconomic indicators, enabling proactive teacher intervention through interpretable risk scoring and a Streamlit dashboard.

