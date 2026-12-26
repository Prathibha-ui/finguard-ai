"""Quick EDA script for the downloaded Kaggle IEEE-CIS dataset.

Run from the project root:
    python -m scripts.explore
"""

from __future__ import annotations

import json

from src.config import (
    TARGET_COL,
    TEST_RATIO,
    TIME_COL,
    TRAIN_IDENTITY_FILE,
    TRAIN_RATIO,
    TRAIN_TRANSACTION_FILE,
    VAL_RATIO,
)
from src.data import get_data_summary, load_raw_data, time_based_split


def main() -> None:
    df = load_raw_data(TRAIN_TRANSACTION_FILE, TRAIN_IDENTITY_FILE)
    summary = get_data_summary(df)
    print("=== IEEE-CIS Dataset Summary ===")
    print(json.dumps(summary, indent=2))

    train_df, val_df, test_df = time_based_split(df, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO)
    print("\n=== Chronological Split Check ===")
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(
            f"{name:5s}: rows={len(part):>7,} | "
            f"DT=[{part[TIME_COL].min():.0f}, {part[TIME_COL].max():.0f}] | "
            f"fraud_rate={part[TARGET_COL].mean()*100:.3f}%"
        )


if __name__ == "__main__":
    main()
