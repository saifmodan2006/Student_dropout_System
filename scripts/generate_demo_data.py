from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dropout_system.data import write_demo_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic student dropout demo data.")
    parser.add_argument("--rows", type=int, default=3500, help="Number of demo records to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    dataset = write_demo_dataset(n_rows=args.rows, random_state=args.seed)
    print(f"Generated {len(dataset)} rows.")
    print(f"Dropout rate: {dataset['dropout'].mean():.2%}")


if __name__ == "__main__":
    main()
