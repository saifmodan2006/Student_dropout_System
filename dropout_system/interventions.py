from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def _value(student: pd.Series | dict, column: str, default=None):
    value = student.get(column, default)
    if pd.isna(value):
        return default
    return value


def academic_average(student: pd.Series | dict) -> float:
    scores = [
        _value(student, "math_score"),
        _value(student, "reading_score"),
        _value(student, "science_score"),
    ]
    valid_scores = [float(score) for score in scores if score is not None]
    if not valid_scores:
        return np.nan
    return float(np.mean(valid_scores))


def _deduplicate(items: Iterable[str], limit: int = 4) -> list[str]:
    seen = set()
    output: list[str] = []
    for item in items:
        if item and item not in seen:
            output.append(item)
            seen.add(item)
        if len(output) >= limit:
            break
    return output


def detect_risk_factors(student: pd.Series | dict) -> list[str]:
    factors: list[str] = []

    attendance = _value(student, "attendance_pct")
    absences = _value(student, "absences_term")
    avg_score = academic_average(student)
    failures = _value(student, "prior_year_failures")
    behavior = _value(student, "behavior_incidents")
    parent = _value(student, "parent_engagement_score")
    study_hours = _value(student, "study_hours_week")
    peer_risk = _value(student, "peer_risk_score")
    stress = _value(student, "socioeconomic_stress_index")
    commute = _value(student, "commute_distance_km")

    if attendance is not None and float(attendance) < 75:
        factors.append("Attendance below 75%")
    elif attendance is not None and float(attendance) < 85:
        factors.append("Attendance trending below target")

    if absences is not None and float(absences) >= 18:
        factors.append("Frequent absences this term")

    if not np.isnan(avg_score) and avg_score < 60:
        factors.append("Low academic performance")
    elif not np.isnan(avg_score) and avg_score < 70:
        factors.append("Academic scores need support")

    if failures is not None and float(failures) >= 2:
        factors.append("Multiple prior course failures")

    if behavior is not None and float(behavior) >= 4:
        factors.append("Repeated behavior incidents")

    if parent is not None and float(parent) < 40:
        factors.append("Low parent or guardian engagement")

    if study_hours is not None and float(study_hours) < 6:
        factors.append("Very low weekly study time")

    if peer_risk is not None and float(peer_risk) > 65:
        factors.append("High peer disengagement exposure")

    if stress is not None and float(stress) > 70:
        factors.append("High socioeconomic stress")

    if _value(student, "internet_access") == "No":
        factors.append("No reliable internet access")

    if _value(student, "working_part_time") == "Yes":
        factors.append("Part-time work may be affecting school time")

    if _value(student, "transfer_student") == "Yes":
        factors.append("Recent school transition")

    if _value(student, "health_issue_flag") == "Yes":
        factors.append("Ongoing health-related learning barrier")

    if commute is not None and float(commute) > 15:
        factors.append("Long commute burden")

    return _deduplicate(factors, limit=5)


def detect_strengths(student: pd.Series | dict) -> list[str]:
    strengths: list[str] = []

    attendance = _value(student, "attendance_pct")
    avg_score = academic_average(student)
    parent = _value(student, "parent_engagement_score")

    if attendance is not None and float(attendance) >= 92:
        strengths.append("Strong attendance")
    if not np.isnan(avg_score) and avg_score >= 80:
        strengths.append("Solid academic performance")
    if parent is not None and float(parent) >= 70:
        strengths.append("High family engagement")
    if _value(student, "extracurricular_participation") == "Yes":
        strengths.append("Connected through extracurriculars")
    if _value(student, "school_support_program") == "Yes":
        strengths.append("Already connected to support services")

    return _deduplicate(strengths, limit=4)


def recommend_interventions(student: pd.Series | dict, risk_band: str | None = None) -> list[str]:
    factors = detect_risk_factors(student)
    actions: list[str] = []

    if any("Attendance" in factor or "absences" in factor for factor in factors):
        actions.append("Assign an attendance mentor and schedule family outreach within one week")

    if any("academic" in factor.lower() or "course failures" in factor.lower() for factor in factors):
        actions.append("Create a tutoring plan with weekly progress checkpoints")

    if any("behavior" in factor.lower() or "peer" in factor.lower() for factor in factors):
        actions.append("Set up a counselor check-in and a positive peer mentor")

    if any("parent" in factor.lower() for factor in factors):
        actions.append("Hold a guardian conference to align on a support plan")

    if any(
        phrase in factor.lower()
        for factor in factors
        for phrase in ("socioeconomic", "internet", "commute", "part-time work", "health")
    ):
        actions.append("Review transport, device, meal, and wellbeing support options")

    if any("study time" in factor.lower() for factor in factors):
        actions.append("Build a structured after-school study routine with teacher follow-up")

    if any("transition" in factor.lower() for factor in factors):
        actions.append("Pair the student with an onboarding buddy and grade-level advisor")

    if risk_band in {"High", "Critical"} and not actions:
        actions.append("Escalate to the student success team for a case review")

    if risk_band == "Critical":
        actions.append("Open a 30-day intervention plan with weekly monitoring")

    return _deduplicate(actions, limit=4)

