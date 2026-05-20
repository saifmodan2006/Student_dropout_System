from __future__ import annotations

import pandas as pd

from .config import DEMO_DATA_PATH, ID_COLUMN, METRICS_PATH, MODEL_PATH, SCORED_DATA_PATH, TARGET_COLUMN, TEMPLATE_PATH
from .data import ensure_project_dirs, write_batch_template, write_demo_dataset
from .modeling import save_training_artifacts, train_model
from .predict import build_batch_template, build_segment_summary, load_metrics, load_pipeline, score_students


def bootstrap_demo_project(force_retrain: bool = False, regenerate_data: bool = False, rows: int = 3500) -> dict[str, str]:
    ensure_project_dirs()
    if regenerate_data or not DEMO_DATA_PATH.exists():
        dataset = write_demo_dataset(n_rows=rows)
    else:
        dataset = pd.read_csv(DEMO_DATA_PATH)

    artifacts_missing = not MODEL_PATH.exists() or not METRICS_PATH.exists()
    if force_retrain or artifacts_missing:
        pipeline, metrics, feature_importance, holdout_predictions = train_model(dataset)
        scored_students = score_students(
            dataset.drop(columns=[TARGET_COLUMN], errors="ignore"),
            pipeline=pipeline,
            threshold=float(metrics["selected_threshold"]),
            sort_by_risk=True,
        ).merge(dataset[[ID_COLUMN, TARGET_COLUMN]], on=ID_COLUMN, how="left")
        save_training_artifacts(
            pipeline=pipeline,
            metrics=metrics,
            feature_importance=feature_importance,
            holdout_predictions=holdout_predictions,
            segment_summary=build_segment_summary(scored_students),
        )
        scored_students.to_csv(SCORED_DATA_PATH, index=False)
    else:
        pipeline = load_pipeline()
        metrics = load_metrics()
        if regenerate_data or force_retrain or not SCORED_DATA_PATH.exists():
            scored_students = score_students(
                dataset.drop(columns=[TARGET_COLUMN], errors="ignore"),
                pipeline=pipeline,
                threshold=float(metrics["selected_threshold"]),
                sort_by_risk=True,
            ).merge(dataset[[ID_COLUMN, TARGET_COLUMN]], on=ID_COLUMN, how="left")
            scored_students.to_csv(SCORED_DATA_PATH, index=False)

    template_reference = dataset.drop(columns=[TARGET_COLUMN], errors="ignore")
    write_batch_template(build_batch_template(template_reference))
    return {
        "dataset_path": str(DEMO_DATA_PATH),
        "scored_dataset_path": str(SCORED_DATA_PATH),
        "model_path": str(MODEL_PATH),
        "metrics_path": str(METRICS_PATH),
        "template_path": str(TEMPLATE_PATH),
    }
