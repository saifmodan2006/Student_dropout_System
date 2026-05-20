from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, average_precision_score, classification_report, confusion_matrix, fbeta_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from .config import CATEGORICAL_COLUMNS, FEATURE_IMPORTANCE_PATH, HOLDOUT_PREDICTIONS_PATH, ID_COLUMN, METRICS_PATH, MODEL_PATH, NUMERIC_COLUMNS, RANDOM_STATE, SEGMENT_REPORT_PATH, TARGET_COLUMN


def build_pipeline(scale_pos_weight: float) -> Pipeline:
    numeric_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
        ]
    )
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_estimators=320,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=2,
        subsample=0.9,
        colsample_bytree=0.85,
        reg_lambda=1.2,
        scale_pos_weight=scale_pos_weight,
        n_jobs=4,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def _to_serializable(value: Any):
    if isinstance(value, dict):
        return {key: _to_serializable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_serializable(item) for item in value]
    if isinstance(value, tuple):
        return [_to_serializable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    return value


def _select_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    candidates = np.linspace(0.2, 0.8, 49)
    evaluations: list[dict[str, float]] = []
    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        evaluations.append(
            {
                "threshold": float(threshold),
                "precision": float(precision_score(y_true, predictions, zero_division=0)),
                "recall": float(recall_score(y_true, predictions, zero_division=0)),
                "f2": float(fbeta_score(y_true, predictions, beta=2, zero_division=0)),
            }
        )
    filtered = [entry for entry in evaluations if entry["precision"] >= 0.35]
    pool = filtered or evaluations
    return max(pool, key=lambda item: (item["f2"], item["recall"], -abs(item["threshold"] - 0.45)))


def _extract_base_feature(feature_name: str) -> str:
    feature_name = feature_name.replace("numeric__", "").replace("categorical__", "")
    for column in CATEGORICAL_COLUMNS:
        prefix = f"{column}_"
        if feature_name.startswith(prefix):
            return column
    return feature_name


def train_model(dataset: pd.DataFrame) -> tuple[Pipeline, dict[str, Any], pd.DataFrame, pd.DataFrame]:
    frame = dataset[[ID_COLUMN] + NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + [TARGET_COLUMN]].copy()
    train_frame, test_frame = train_test_split(
        frame,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=frame[TARGET_COLUMN],
    )

    x_train = train_frame[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS]
    y_train = train_frame[TARGET_COLUMN].astype(int)
    x_test = test_frame[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS]
    y_test = test_frame[TARGET_COLUMN].astype(int)

    positive_count = int(y_train.sum())
    negative_count = int(len(y_train) - positive_count)
    pipeline = build_pipeline(scale_pos_weight=max(negative_count / max(positive_count, 1), 1.0))
    pipeline.fit(x_train, y_train)

    test_probabilities = pipeline.predict_proba(x_test)[:, 1]
    threshold_info = _select_threshold(y_test.to_numpy(), test_probabilities)
    selected_threshold = threshold_info["threshold"]
    test_predictions = (test_probabilities >= selected_threshold).astype(int)

    confusion = confusion_matrix(y_test, test_predictions)
    metrics: dict[str, Any] = {
        "selected_threshold": selected_threshold,
        "roc_auc": roc_auc_score(y_test, test_probabilities),
        "average_precision": average_precision_score(y_test, test_probabilities),
        "accuracy": accuracy_score(y_test, test_predictions),
        "precision": precision_score(y_test, test_predictions, zero_division=0),
        "recall": recall_score(y_test, test_predictions, zero_division=0),
        "f2_score": fbeta_score(y_test, test_predictions, beta=2, zero_division=0),
        "positive_rate_train": y_train.mean(),
        "positive_rate_test": y_test.mean(),
        "training_rows": len(train_frame),
        "holdout_rows": len(test_frame),
        "confusion_matrix": {
            "true_negative": int(confusion[0, 0]),
            "false_positive": int(confusion[0, 1]),
            "false_negative": int(confusion[1, 0]),
            "true_positive": int(confusion[1, 1]),
        },
        "classification_report": classification_report(y_test, test_predictions, output_dict=True, zero_division=0),
        "threshold_search": threshold_info,
    }

    transformed_features = pipeline.named_steps["preprocessor"].get_feature_names_out()
    feature_importance = (
        pd.DataFrame(
            {
                "feature": transformed_features,
                "importance": pipeline.named_steps["model"].feature_importances_,
            }
        )
        .assign(base_feature=lambda frame: frame["feature"].map(_extract_base_feature))
        .groupby("base_feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
        .rename(columns={"base_feature": "feature"})
        .reset_index(drop=True)
    )

    holdout_predictions = test_frame.copy()
    holdout_predictions["dropout_probability"] = np.round(test_probabilities, 4)
    holdout_predictions["predicted_dropout"] = test_predictions.astype(int)

    return pipeline, _to_serializable(metrics), feature_importance, holdout_predictions


def save_training_artifacts(
    pipeline: Pipeline,
    metrics: dict[str, Any],
    feature_importance: pd.DataFrame,
    holdout_predictions: pd.DataFrame,
    segment_summary: pd.DataFrame,
) -> None:
    joblib.dump(pipeline, MODEL_PATH)
    with METRICS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(_to_serializable(metrics), handle, indent=2)
    feature_importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
    holdout_predictions.to_csv(HOLDOUT_PREDICTIONS_PATH, index=False)
    segment_summary.to_csv(SEGMENT_REPORT_PATH, index=False)

