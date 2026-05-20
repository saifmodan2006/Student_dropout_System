from dropout_system.data import generate_synthetic_student_data
from dropout_system.modeling import train_model
from dropout_system.predict import score_students


def test_training_and_scoring_smoke():
    dataset = generate_synthetic_student_data(n_rows=300, random_state=7)
    pipeline, metrics, feature_importance, holdout_predictions = train_model(dataset)

    scored = score_students(
        dataset.drop(columns=["dropout"]).head(20),
        pipeline=pipeline,
        threshold=float(metrics["selected_threshold"]),
        sort_by_risk=False,
    )

    assert len(scored) == 20
    assert "dropout_probability" in scored.columns
    assert "risk_band" in scored.columns
    assert scored["dropout_probability"].between(0, 1).all()
    assert not feature_importance.empty
    assert not holdout_predictions.empty
    assert isinstance(metrics["roc_auc"], float)
    assert set(scored["flag_for_intervention"].unique()).issubset({"Yes", "No"})
    assert isinstance(scored["recommended_actions"].iloc[0], str)


def test_scoring_handles_missing_columns():
    dataset = generate_synthetic_student_data(n_rows=200, random_state=11)
    pipeline, metrics, _, _ = train_model(dataset)

    partial = dataset.drop(columns=["dropout", "internet_access", "guardian_education"]).head(5)
    scored = score_students(partial, pipeline=pipeline, threshold=float(metrics["selected_threshold"]))

    assert len(scored) == 5
    assert "internet_access" in scored.columns
    assert "guardian_education" in scored.columns
    assert scored["dropout_probability"].between(0, 1).all()
