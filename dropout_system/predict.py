from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from .config import FEATURE_COLUMNS, FEATURE_IMPORTANCE_PATH, ID_COLUMN, METRICS_PATH, MODEL_PATH
from .interventions import academic_average, detect_risk_factors, detect_strengths, recommend_interventions


def load_pipeline():
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict:
    with METRICS_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_feature_importance() -> pd.DataFrame:
    return pd.read_csv(FEATURE_IMPORTANCE_PATH)


def probability_to_risk_band(probability: float, threshold: float) -> str:
    moderate_cutoff = max(0.15, threshold * 0.55)
    critical_cutoff = min(0.8, threshold + 0.18)
    if probability >= critical_cutoff:
        return "Critical"
    if probability >= threshold:
        return "High"
    if probability >= moderate_cutoff:
        return "Moderate"
    return "Low"


def score_students(students: pd.DataFrame, pipeline, threshold: float, sort_by_risk: bool = False) -> pd.DataFrame:
    scored = students.copy()
    if ID_COLUMN not in scored.columns:
        scored.insert(0, ID_COLUMN, [f"NEW-{idx + 1:04d}" for idx in range(len(scored))])
    for column in FEATURE_COLUMNS:
        if column not in scored.columns:
            scored[column] = np.nan

    probabilities = pipeline.predict_proba(scored[FEATURE_COLUMNS])[:, 1]
    scored["academic_average"] = scored.apply(academic_average, axis=1).round(1)
    scored["dropout_probability"] = np.round(probabilities, 4)
    scored["risk_band"] = [probability_to_risk_band(probability, threshold) for probability in probabilities]
    scored["flag_for_intervention"] = np.where(probabilities >= threshold, "Yes", "No")
    scored["risk_factors"] = scored.apply(lambda row: "; ".join(detect_risk_factors(row)), axis=1)
    scored["recommended_actions"] = scored.apply(lambda row: "; ".join(recommend_interventions(row, row["risk_band"])), axis=1)
    scored["strengths"] = scored.apply(lambda row: "; ".join(detect_strengths(row)), axis=1)
    if sort_by_risk:
        scored = scored.sort_values("dropout_probability", ascending=False).reset_index(drop=True)
    return scored


def build_batch_template(reference_frame: pd.DataFrame) -> pd.DataFrame:
    columns = [column for column in reference_frame.columns if column != "dropout"]
    return reference_frame[columns].head(5).copy()


def build_segment_summary(scored_students: pd.DataFrame) -> pd.DataFrame:
    summaries: list[pd.DataFrame] = []
    for segment_column in ("grade_level", "district", "gender"):
        if segment_column not in scored_students.columns:
            continue
        summary = (
            scored_students.groupby(segment_column, dropna=False)
            .agg(
                student_count=(ID_COLUMN, "count"),
                avg_risk=("dropout_probability", "mean"),
                intervention_rate=("flag_for_intervention", lambda values: (values == "Yes").mean()),
                critical_rate=("risk_band", lambda values: (values == "Critical").mean()),
            )
            .reset_index()
            .rename(columns={segment_column: "segment_value"})
        )
        summary.insert(0, "segment", segment_column)
        summaries.append(summary)
    if not summaries:
        return pd.DataFrame(columns=["segment", "segment_value", "student_count", "avg_risk", "intervention_rate", "critical_rate"])
    combined = pd.concat(summaries, ignore_index=True)
    combined[["avg_risk", "intervention_rate", "critical_rate"]] = combined[["avg_risk", "intervention_rate", "critical_rate"]].round(4)
    return combined.sort_values(["segment", "intervention_rate"], ascending=[True, False]).reset_index(drop=True)

