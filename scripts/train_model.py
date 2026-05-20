from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dropout_system.predict import load_metrics
from dropout_system.workflow import bootstrap_demo_project


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the student dropout prediction model.")
    parser.add_argument("--rows", type=int, default=3500, help="Number of rows for demo data generation.")
    parser.add_argument("--regenerate-data", action="store_true", help="Regenerate synthetic demo data before training.")
    args = parser.parse_args()

    artifacts = bootstrap_demo_project(force_retrain=True, regenerate_data=args.regenerate_data, rows=args.rows)
    metrics = load_metrics()

    print("Artifacts generated:")
    for label, path in artifacts.items():
        print(f"- {label}: {path}")

    print("\nModel metrics:")
    print(
        json.dumps(
            {
                "selected_threshold": metrics["selected_threshold"],
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["average_precision"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f2_score": metrics["f2_score"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
