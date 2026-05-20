from __future__ import annotations

from io import StringIO

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from dropout_system.config import FEATURE_COLUMNS, SCORED_DATA_PATH, SEGMENT_REPORT_PATH, TARGET_COLUMN, TEMPLATE_PATH
from dropout_system.predict import build_segment_summary, load_feature_importance, load_metrics, load_pipeline, score_students
from dropout_system.workflow import bootstrap_demo_project


st.set_page_config(page_title="Student Dropout Early Warning System", page_icon="🏫", layout="wide")


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;700&display=swap');
        html, body, [class*="css"]  { font-family: 'IBM Plex Sans', sans-serif; color: #112a1f; }
        [data-testid="stAppViewContainer"] {
            background: radial-gradient(circle at top left, rgba(224, 244, 232, 0.9) 0%, rgba(247, 241, 227, 0.85) 40%, rgba(233, 240, 249, 0.9) 100%);
        }
        .block-container { max-width: 1320px; padding-top: 1.8rem; padding-bottom: 2rem; }
        h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; letter-spacing: -0.03em; }
        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.8);
            border: 1px solid rgba(17, 42, 31, 0.1);
            border-radius: 18px;
            padding: 0.8rem 1rem;
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.06);
        }
        .hero {
            background: linear-gradient(135deg, rgba(13, 148, 136, 0.12), rgba(217, 119, 6, 0.1));
            border: 1px solid rgba(17, 42, 31, 0.08);
            border-radius: 26px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1rem;
        }
        .hero p { color: #476255; margin-bottom: 0; max-width: 900px; }
        .pill { display: inline-block; padding: 0.28rem 0.75rem; border-radius: 999px; font-weight: 700; margin-top: 0.35rem; }
        .pill.low { background: rgba(15, 118, 110, 0.12); color: #0f766e; }
        .pill.moderate { background: rgba(202, 138, 4, 0.14); color: #9a6700; }
        .pill.high { background: rgba(220, 38, 38, 0.1); color: #b91c1c; }
        .pill.critical { background: rgba(127, 29, 29, 0.12); color: #7f1d1d; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def risk_band_class(risk_band: str) -> str:
    return risk_band.lower()


def to_csv_download(frame: pd.DataFrame) -> str:
    buffer = StringIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue()


@st.cache_resource(show_spinner=False)
def prepare_project():
    bootstrap_demo_project(force_retrain=False, regenerate_data=False)
    return load_pipeline()


@st.cache_data(show_spinner=False)
def get_metrics() -> dict:
    return load_metrics()


@st.cache_data(show_spinner=False)
def get_scored_demo_data() -> pd.DataFrame:
    return pd.read_csv(SCORED_DATA_PATH)


@st.cache_data(show_spinner=False)
def get_feature_importance() -> pd.DataFrame:
    return load_feature_importance()


@st.cache_data(show_spinner=False)
def get_segment_summary() -> pd.DataFrame:
    if SEGMENT_REPORT_PATH.exists():
        return pd.read_csv(SEGMENT_REPORT_PATH)
    return build_segment_summary(get_scored_demo_data())


def filter_demo_data(dataset: pd.DataFrame):
    filtered = dataset.copy()
    st.sidebar.markdown("### Cohort filters")
    grade_options = sorted(filtered["grade_level"].dropna().unique().tolist())
    district_options = sorted(filtered["district"].dropna().unique().tolist())
    risk_options = ["Low", "Moderate", "High", "Critical"]

    selected_grades = st.sidebar.multiselect("Grade level", grade_options, default=grade_options)
    selected_districts = st.sidebar.multiselect("District", district_options, default=district_options)
    selected_risk = st.sidebar.multiselect("Risk band", risk_options, default=risk_options)
    threshold_default = float(get_metrics()["selected_threshold"])
    intervention_threshold = st.sidebar.slider("Intervention threshold", 0.20, 0.80, float(round(threshold_default, 2)), 0.01)

    filtered = filtered[
        filtered["grade_level"].isin(selected_grades)
        & filtered["district"].isin(selected_districts)
        & filtered["risk_band"].isin(selected_risk)
    ]
    return filtered, intervention_threshold


def render_dashboard(filtered: pd.DataFrame, threshold: float) -> None:
    flagged = filtered[filtered["dropout_probability"] >= threshold].copy()
    average_risk = filtered["dropout_probability"].mean() if not filtered.empty else 0.0
    actual_dropout_rate = filtered[TARGET_COLUMN].mean() if TARGET_COLUMN in filtered.columns and not filtered.empty else np.nan

    cols = st.columns(4)
    cols[0].metric("Students in view", f"{len(filtered):,}")
    cols[1].metric("Flagged for intervention", f"{len(flagged):,}")
    cols[2].metric("Average risk", f"{average_risk:.1%}")
    cols[3].metric("Observed dropout rate", f"{actual_dropout_rate:.1%}" if not np.isnan(actual_dropout_rate) else "N/A")

    risk_distribution = (
        filtered.groupby("risk_band", dropna=False)
        .size()
        .reset_index(name="students")
        .assign(risk_band=lambda frame: pd.Categorical(frame["risk_band"], categories=["Low", "Moderate", "High", "Critical"], ordered=True))
        .sort_values("risk_band")
    )
    band_chart = (
        alt.Chart(risk_distribution)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
        .encode(
            x=alt.X("risk_band:N", title="Risk band"),
            y=alt.Y("students:Q", title="Students"),
            color=alt.Color("risk_band:N", scale=alt.Scale(domain=["Low", "Moderate", "High", "Critical"], range=["#0f766e", "#c98916", "#dc2626", "#7f1d1d"]), legend=None),
            tooltip=["risk_band", "students"],
        )
        .properties(height=320, title="Risk distribution")
    )
    scatter_chart = (
        alt.Chart(filtered)
        .mark_circle(size=75, opacity=0.7)
        .encode(
            x=alt.X("attendance_pct:Q", title="Attendance %"),
            y=alt.Y("academic_average:Q", title="Average exam score"),
            color=alt.Color("risk_band:N", scale=alt.Scale(domain=["Low", "Moderate", "High", "Critical"], range=["#0f766e", "#c98916", "#dc2626", "#7f1d1d"])),
            tooltip=["student_id", "grade_level", "attendance_pct", "academic_average", "dropout_probability", "risk_band"],
        )
        .properties(height=320, title="Attendance vs academic performance")
    )
    chart_cols = st.columns(2)
    chart_cols[0].altair_chart(band_chart, use_container_width=True)
    chart_cols[1].altair_chart(scatter_chart, use_container_width=True)

    queue_columns = ["student_id", "grade_level", "district", "attendance_pct", "academic_average", "dropout_probability", "risk_band", "risk_factors", "recommended_actions"]
    intervention_queue = flagged.sort_values("dropout_probability", ascending=False)[queue_columns].head(25)
    st.subheader("Intervention queue")
    st.caption("Students at or above the selected threshold, prioritized by model probability.")
    st.dataframe(intervention_queue, use_container_width=True, hide_index=True)
    st.download_button("Download intervention queue", to_csv_download(flagged.sort_values("dropout_probability", ascending=False)), "intervention_queue.csv", "text/csv")


def render_individual_scoring(pipeline, threshold: float, demo_data: pd.DataFrame) -> None:
    numeric_defaults = demo_data.median(numeric_only=True).to_dict()
    st.subheader("Individual student scoring")
    st.caption("Score a student profile and get risk factors, strengths, and recommended actions.")

    with st.form("student_scoring_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            student_id = st.text_input("Student ID", value="NEW-1001")
            age = st.number_input("Age", min_value=12, max_value=21, value=int(round(numeric_defaults.get("age", 15))))
            grade_level = st.selectbox("Grade level", sorted(demo_data["grade_level"].dropna().unique()), index=2)
            gender = st.selectbox("Gender", sorted(demo_data["gender"].dropna().unique()), index=0)
            district = st.selectbox("District", sorted(demo_data["district"].dropna().unique()), index=0)
            attendance_pct = st.slider("Attendance %", 50.0, 100.0, float(round(numeric_defaults.get("attendance_pct", 86.0), 1)), 0.5)
            absences_term = st.number_input("Absences this term", min_value=0, max_value=40, value=int(round(numeric_defaults.get("absences_term", 8))))
            study_hours_week = st.slider("Study hours per week", 0.0, 30.0, float(round(numeric_defaults.get("study_hours_week", 8.0), 1)), 0.5)
        with col2:
            math_score = st.slider("Math score", 0.0, 100.0, float(round(numeric_defaults.get("math_score", 68.0), 1)), 0.5)
            reading_score = st.slider("Reading score", 0.0, 100.0, float(round(numeric_defaults.get("reading_score", 70.0), 1)), 0.5)
            science_score = st.slider("Science score", 0.0, 100.0, float(round(numeric_defaults.get("science_score", 69.0), 1)), 0.5)
            behavior_incidents = st.number_input("Behavior incidents", min_value=0, max_value=12, value=int(round(numeric_defaults.get("behavior_incidents", 1))))
            parent_engagement_score = st.slider("Parent engagement score", 0.0, 100.0, float(round(numeric_defaults.get("parent_engagement_score", 60.0), 1)), 1.0)
            socioeconomic_stress_index = st.slider("Socioeconomic stress index", 0.0, 100.0, float(round(numeric_defaults.get("socioeconomic_stress_index", 50.0), 1)), 1.0)
            peer_risk_score = st.slider("Peer risk score", 0.0, 100.0, float(round(numeric_defaults.get("peer_risk_score", 40.0), 1)), 1.0)
        with col3:
            counseling_sessions = st.number_input("Counseling sessions", min_value=0, max_value=12, value=int(round(numeric_defaults.get("counseling_sessions", 1))))
            prior_year_failures = st.number_input("Prior year failures", min_value=0, max_value=5, value=int(round(numeric_defaults.get("prior_year_failures", 0))))
            commute_distance_km = st.slider("Commute distance (km)", 0.0, 30.0, float(round(numeric_defaults.get("commute_distance_km", 6.0), 1)), 0.5)
            internet_access = st.selectbox("Internet access", ["Yes", "No"], index=0)
            extracurricular_participation = st.selectbox("Extracurricular participation", ["Yes", "No"], index=0)
            lunch_support = st.selectbox("Lunch support", ["None", "Reduced", "Free"], index=0)
            guardian_education = st.selectbox("Guardian education", ["Primary", "Secondary", "Bachelors", "Masters"], index=1)
            school_support_program = st.selectbox("School support program", ["Yes", "No"], index=1)
            health_issue_flag = st.selectbox("Health issue flag", ["No", "Yes"], index=0)
            working_part_time = st.selectbox("Working part-time", ["No", "Yes"], index=0)
            transfer_student = st.selectbox("Transfer student", ["No", "Yes"], index=0)
        submitted = st.form_submit_button("Score student")

    if submitted:
        input_frame = pd.DataFrame([{
            "student_id": student_id,
            "age": age,
            "attendance_pct": attendance_pct,
            "absences_term": absences_term,
            "math_score": math_score,
            "reading_score": reading_score,
            "science_score": science_score,
            "study_hours_week": study_hours_week,
            "behavior_incidents": behavior_incidents,
            "parent_engagement_score": parent_engagement_score,
            "socioeconomic_stress_index": socioeconomic_stress_index,
            "peer_risk_score": peer_risk_score,
            "counseling_sessions": counseling_sessions,
            "prior_year_failures": prior_year_failures,
            "commute_distance_km": commute_distance_km,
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
        }])
        scored = score_students(input_frame, pipeline=pipeline, threshold=threshold)
        result = scored.iloc[0]
        percentile = (demo_data["dropout_probability"] <= result["dropout_probability"]).mean() * 100

        st.markdown(
            f"""
            <div class="hero">
                <h3 style="margin-bottom:0.35rem;">Prediction result</h3>
                <p>Estimated dropout probability: <strong>{result["dropout_probability"]:.1%}</strong></p>
                <span class="pill {risk_band_class(result["risk_band"])}">{result["risk_band"]}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(float(result["dropout_probability"]))
        cols = st.columns(3)
        cols[0].metric("Intervention flag", result["flag_for_intervention"])
        cols[1].metric("Academic average", f"{result['academic_average']:.1f}")
        cols[2].metric("Risk percentile vs demo cohort", f"{percentile:.0f}th")
        st.write("**Primary risk factors**")
        st.write(result["risk_factors"] or "No major risk factors detected.")
        st.write("**Suggested actions**")
        st.write(result["recommended_actions"] or "Continue standard monitoring.")
        st.write("**Protective strengths**")
        st.write(result["strengths"] or "No standout protective strengths captured in the current profile.")


def render_batch_scoring(pipeline, threshold: float) -> None:
    st.subheader("Batch CSV scoring")
    st.caption("Upload a CSV with the project feature columns. The app will return risk scores, factors, and actions.")
    with TEMPLATE_PATH.open("r", encoding="utf-8") as handle:
        template_csv = handle.read()
    st.download_button("Download CSV template", template_csv, "batch_upload_template.csv", "text/csv")

    uploaded_file = st.file_uploader("Upload student CSV", type=["csv"])
    if not uploaded_file:
        st.dataframe(pd.DataFrame({"Required columns": FEATURE_COLUMNS}), use_container_width=True, hide_index=True)
        return

    batch_frame = pd.read_csv(uploaded_file)
    missing_columns = [column for column in FEATURE_COLUMNS if column not in batch_frame.columns]
    if missing_columns:
        st.error(f"Missing required columns: {', '.join(missing_columns)}")
        return
    if "student_id" not in batch_frame.columns:
        st.info("No `student_id` column found. The app will create IDs automatically.")

    scored_batch = score_students(batch_frame, pipeline=pipeline, threshold=threshold, sort_by_risk=True)
    cols = st.columns(3)
    cols[0].metric("Uploaded students", f"{len(scored_batch):,}")
    cols[1].metric("Flagged students", f"{int((scored_batch['flag_for_intervention'] == 'Yes').sum()):,}")
    cols[2].metric("Average risk", f"{scored_batch['dropout_probability'].mean():.1%}")
    st.dataframe(scored_batch.head(50), use_container_width=True, hide_index=True)
    st.download_button("Download scored batch", to_csv_download(scored_batch), "scored_student_batch.csv", "text/csv")

    risk_chart = (
        alt.Chart(scored_batch)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
        .encode(
            x=alt.X("risk_band:N", sort=["Low", "Moderate", "High", "Critical"]),
            y="count():Q",
            color=alt.Color("risk_band:N", scale=alt.Scale(domain=["Low", "Moderate", "High", "Critical"], range=["#0f766e", "#c98916", "#dc2626", "#7f1d1d"]), legend=None),
        )
        .properties(height=280, title="Risk mix in uploaded batch")
    )
    st.altair_chart(risk_chart, use_container_width=True)


def render_model_insights(metrics: dict, feature_importance: pd.DataFrame, segment_summary: pd.DataFrame) -> None:
    st.subheader("Model insights")
    st.caption("Holdout evaluation and segment-level risk patterns from the demo training run.")
    cols = st.columns(5)
    cols[0].metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    cols[1].metric("Avg precision", f"{metrics['average_precision']:.3f}")
    cols[2].metric("Precision", f"{metrics['precision']:.3f}")
    cols[3].metric("Recall", f"{metrics['recall']:.3f}")
    cols[4].metric("Decision threshold", f"{metrics['selected_threshold']:.2f}")

    importance_chart = (
        alt.Chart(feature_importance.head(12))
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
        .encode(
            x=alt.X("importance:Q", title="Importance"),
            y=alt.Y("feature:N", sort="-x", title=None),
            color=alt.value("#0f766e"),
            tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")],
        )
        .properties(height=360, title="Top feature drivers")
    )
    st.altair_chart(importance_chart, use_container_width=True)

    confusion = metrics["confusion_matrix"]
    confusion_frame = pd.DataFrame(
        [
            {"Metric": "True negative", "Value": confusion["true_negative"]},
            {"Metric": "False positive", "Value": confusion["false_positive"]},
            {"Metric": "False negative", "Value": confusion["false_negative"]},
            {"Metric": "True positive", "Value": confusion["true_positive"]},
        ]
    )
    st.write("**Confusion matrix**")
    st.dataframe(confusion_frame, use_container_width=True, hide_index=True)
    st.write("**Segment risk hotspots**")
    hotspot_view = segment_summary[segment_summary["student_count"] >= 20].sort_values(["intervention_rate", "avg_risk"], ascending=False)
    st.dataframe(hotspot_view.head(15), use_container_width=True, hide_index=True)


def main() -> None:
    inject_styles()
    with st.spinner("Preparing demo data and model artifacts..."):
        pipeline = prepare_project()
    metrics = get_metrics()
    demo_data = get_scored_demo_data()
    feature_importance = get_feature_importance()
    segment_summary = get_segment_summary()
    filtered_demo, threshold = filter_demo_data(demo_data)

    st.markdown(
        """
        <div class="hero">
            <h1 style="margin-bottom:0.4rem;">Student Dropout Early Warning System</h1>
            <p>Predict dropout risk from attendance, grades, and socioeconomic signals. Explore the current cohort, score individual students, upload batches, and generate intervention-ready outputs for teachers and counselors.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.sidebar.button("Regenerate demo data and retrain model"):
        with st.spinner("Retraining the model and rebuilding artifacts..."):
            bootstrap_demo_project(force_retrain=True, regenerate_data=True)
            st.cache_data.clear()
            st.cache_resource.clear()
        st.rerun()

    tabs = st.tabs(["Dashboard", "Individual Scoring", "Batch Upload", "Model Insights"])
    with tabs[0]:
        render_dashboard(filtered_demo, threshold)
    with tabs[1]:
        render_individual_scoring(pipeline, threshold, demo_data)
    with tabs[2]:
        render_batch_scoring(pipeline, threshold)
    with tabs[3]:
        render_model_insights(metrics, feature_importance, segment_summary)


if __name__ == "__main__":
    main()
