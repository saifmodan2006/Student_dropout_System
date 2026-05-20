from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, DEMO_DATA_PATH, MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR, TEMPLATE_PATH


def ensure_project_dirs() -> None:
    for directory in (DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def generate_synthetic_student_data(n_rows: int = 3500, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    index = np.arange(1, n_rows + 1)

    grade_levels = np.array(["Grade 8", "Grade 9", "Grade 10", "Grade 11", "Grade 12"])
    districts = np.array(["North", "South", "East", "West", "Central"])
    genders = np.array(["Female", "Male", "Non-binary"])

    grade_level = rng.choice(grade_levels, size=n_rows, p=[0.18, 0.22, 0.22, 0.2, 0.18])
    district = rng.choice(districts, size=n_rows, p=[0.2, 0.21, 0.18, 0.19, 0.22])
    gender = rng.choice(genders, size=n_rows, p=[0.49, 0.48, 0.03])

    grade_to_age = {"Grade 8": 13, "Grade 9": 14, "Grade 10": 15, "Grade 11": 16, "Grade 12": 17}
    age = np.array([grade_to_age[level] for level in grade_level]) + rng.integers(0, 3, size=n_rows)

    academic_readiness = rng.normal(0, 1, size=n_rows)
    engagement = rng.normal(0, 1, size=n_rows)
    economic_pressure = rng.normal(0, 1, size=n_rows)
    behavioral_risk = rng.normal(0, 1, size=n_rows)
    support_strength = rng.normal(0, 1, size=n_rows)

    attendance_pct = np.clip(
        87 + 4.5 * engagement - 3.5 * behavioral_risk - 2.0 * economic_pressure + rng.normal(0, 5, size=n_rows),
        55,
        100,
    )
    absences_term = np.clip(np.round((100 - attendance_pct) / 1.8 + rng.poisson(2.5, size=n_rows)), 0, 35).astype(int)

    math_score = np.clip(
        68 + 11 * academic_readiness + 3 * engagement - 2 * economic_pressure - 2 * behavioral_risk + rng.normal(0, 8, size=n_rows),
        35,
        100,
    )
    reading_score = np.clip(
        71 + 9 * academic_readiness + 4 * engagement - 2 * economic_pressure + rng.normal(0, 7, size=n_rows),
        35,
        100,
    )
    science_score = np.clip(
        69 + 10 * academic_readiness + 3 * engagement - 2 * economic_pressure - 1.5 * behavioral_risk + rng.normal(0, 8, size=n_rows),
        35,
        100,
    )
    study_hours_week = np.clip(
        9 + 2.8 * academic_readiness + 1.8 * engagement - 1.8 * economic_pressure + rng.normal(0, 2.5, size=n_rows),
        0,
        25,
    )

    behavior_incidents = np.clip(
        np.round(1.3 + 1.8 * np.maximum(behavioral_risk, -0.5) + 0.4 * economic_pressure + rng.normal(0, 1.2, size=n_rows)),
        0,
        10,
    ).astype(int)
    parent_engagement_score = np.clip(
        60 + 10 * support_strength + 4 * engagement - 8 * economic_pressure + rng.normal(0, 12, size=n_rows),
        0,
        100,
    )
    socioeconomic_stress_index = np.clip(
        48 + 16 * economic_pressure + 4 * behavioral_risk + rng.normal(0, 10, size=n_rows),
        0,
        100,
    )
    peer_risk_score = np.clip(
        40 + 12 * behavioral_risk + 5 * economic_pressure - 3 * engagement + rng.normal(0, 12, size=n_rows),
        0,
        100,
    )
    counseling_sessions = np.clip(
        np.round(0.8 + 0.3 * np.maximum(behavioral_risk, 0) + rng.poisson(1.0, size=n_rows)),
        0,
        8,
    ).astype(int)
    prior_year_failures = np.clip(
        np.round(
            0.4
            + 0.6 * (math_score < 60).astype(int)
            + 0.7 * np.maximum(behavioral_risk, 0)
            + 0.3 * np.maximum(economic_pressure, 0)
            + rng.normal(0, 0.7, size=n_rows)
        ),
        0,
        4,
    ).astype(int)
    commute_distance_km = np.clip(rng.gamma(shape=2.4, scale=3.0, size=n_rows) + np.maximum(economic_pressure, 0), 0.5, 25)

    internet_access = np.where(rng.random(size=n_rows) < _sigmoid(1.6 - 1.3 * economic_pressure), "Yes", "No")
    extracurricular_participation = np.where(
        rng.random(size=n_rows) < _sigmoid(0.25 + 0.7 * engagement + 0.5 * support_strength - 0.6 * economic_pressure),
        "Yes",
        "No",
    )
    lunch_support = np.select([economic_pressure > 0.8, economic_pressure > 0.1], ["Free", "Reduced"], default="None")
    guardian_education = np.select(
        [support_strength > 0.9, support_strength > 0.1, support_strength > -0.8],
        ["Masters", "Bachelors", "Secondary"],
        default="Primary",
    )
    school_support_program = np.where(
        rng.random(size=n_rows) < _sigmoid(-0.2 + 0.6 * economic_pressure + 0.5 * behavioral_risk),
        "Yes",
        "No",
    )
    health_issue_flag = np.where(rng.random(size=n_rows) < 0.12, "Yes", "No")
    transfer_student = np.where(rng.random(size=n_rows) < 0.14, "Yes", "No")

    upper_grades = np.isin(grade_level, ["Grade 11", "Grade 12"]).astype(float)
    working_prob = _sigmoid(-2.0 + 1.3 * upper_grades + 0.8 * economic_pressure)
    working_part_time = np.where(rng.random(size=n_rows) < working_prob, "Yes", "No")

    academic_avg = (math_score + reading_score + science_score) / 3
    dropout_logit = (
        -2.35
        + 0.08 * np.maximum(78 - attendance_pct, 0)
        + 0.06 * np.maximum(65 - academic_avg, 0)
        + 0.33 * prior_year_failures
        + 0.18 * behavior_incidents
        + 0.04 * np.maximum(45 - parent_engagement_score, 0)
        + 0.025 * np.maximum(peer_risk_score - 55, 0)
        + 0.018 * np.maximum(socioeconomic_stress_index - 65, 0)
        + 0.12 * (working_part_time == "Yes")
        + 0.16 * (transfer_student == "Yes")
        + 0.14 * (health_issue_flag == "Yes")
        + 0.18 * upper_grades
        + 0.22 * (internet_access == "No")
        - 0.20 * (extracurricular_participation == "Yes")
        - 0.18 * (school_support_program == "Yes")
    )

    dropout_probability = _sigmoid(dropout_logit)
    dropout = rng.binomial(1, dropout_probability).astype(int)

    dataset = pd.DataFrame(
        {
            "student_id": [f"STU-{value:05d}" for value in index],
            "age": age.astype(int),
            "attendance_pct": np.round(attendance_pct, 1),
            "absences_term": absences_term,
            "math_score": np.round(math_score, 1),
            "reading_score": np.round(reading_score, 1),
            "science_score": np.round(science_score, 1),
            "study_hours_week": np.round(study_hours_week, 1),
            "behavior_incidents": behavior_incidents,
            "parent_engagement_score": np.round(parent_engagement_score, 1),
            "socioeconomic_stress_index": np.round(socioeconomic_stress_index, 1),
            "peer_risk_score": np.round(peer_risk_score, 1),
            "counseling_sessions": counseling_sessions,
            "prior_year_failures": prior_year_failures,
            "commute_distance_km": np.round(commute_distance_km, 1),
            "grade_level": grade_level,
            "gender": gender,
            "district": district,
            "internet_access": internet_access,
            "extracurricular_participation": extracurricular_participation,
            "lunch_support": lunch_support,
            "guardian_education": guardian_education,
            "school_support_program": school_support_program,
            "health_issue_flag": health_issue_flag,
            "working_part_time": working_part_time,
            "transfer_student": transfer_student,
            "dropout": dropout,
        }
    )

    for column in ["parent_engagement_score", "study_hours_week", "guardian_education", "internet_access", "commute_distance_km"]:
        mask = rng.random(size=n_rows) < 0.025
        dataset.loc[mask, column] = np.nan

    return dataset


def write_demo_dataset(path: Path = DEMO_DATA_PATH, n_rows: int = 3500, random_state: int = 42) -> pd.DataFrame:
    ensure_project_dirs()
    dataset = generate_synthetic_student_data(n_rows=n_rows, random_state=random_state)
    dataset.to_csv(path, index=False)
    return dataset


def write_batch_template(reference_frame: pd.DataFrame | None = None) -> pd.DataFrame:
    ensure_project_dirs()
    if reference_frame is None or reference_frame.empty:
        reference_frame = generate_synthetic_student_data(n_rows=5, random_state=84).drop(columns=["dropout"])
    template = reference_frame.head(5).copy()
    template.to_csv(TEMPLATE_PATH, index=False)
    return template
