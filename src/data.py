"""Data loading, EDA summary, column cleaning, and time-based splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import ID_COL, MAX_MISSING_RATIO, TARGET_COL, TIME_COL


def load_raw_data(
    transaction_path: Path,
    identity_path: Path | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load IEEE-CIS training tables and left-join identity onto transactions.

    We use Kaggle's train_* files because test_* files have no isFraud labels.
    """
    if not Path(transaction_path).exists():
        raise FileNotFoundError(
            f"Missing {transaction_path}. Download IEEE-CIS Fraud Detection from Kaggle "
            f"and place train_transaction.csv and train_identity.csv in {Path(transaction_path).parent}."
        )

    tx = pd.read_csv(transaction_path, nrows=nrows)

    if identity_path is not None and Path(identity_path).exists():
        identity = pd.read_csv(identity_path)
        if identity[ID_COL].duplicated().any():
            raise ValueError(f"Duplicate {ID_COL} found in identity table.")
        df = tx.merge(identity, on=ID_COL, how="left")
    else:
        df = tx

    if df[ID_COL].duplicated().any():
        raise ValueError(f"Duplicate {ID_COL} found after merging tables.")

    return df


def get_data_summary(df: pd.DataFrame) -> dict:
    """Compute real exploratory stats from a loaded DataFrame."""
    missing_pct = (df.isna().mean() * 100).sort_values(ascending=False)
    id_cols = [c for c in df.columns if c.startswith("id_")]
    has_identity_rate = float(df[id_cols].notna().any(axis=1).mean()) if id_cols else 0.0

    time_min = float(df[TIME_COL].min())
    time_max = float(df[TIME_COL].max())
    span_days = (time_max - time_min) / 86400.0

    summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_transaction_ids": int(df[ID_COL].duplicated().sum()),
        "time_dt_min": time_min,
        "time_dt_max": time_max,
        "time_span_days": round(span_days, 2),
        "identity_coverage_pct": round(has_identity_rate * 100, 2),
        "top_15_missing_pct": {k: round(float(v), 2) for k, v in missing_pct.head(15).items()},
        "columns_over_90pct_missing": int((missing_pct > 90.0).sum()),
        "columns_over_50pct_missing": int((missing_pct > 50.0).sum()),
    }

    if TARGET_COL in df.columns:
        fraud_count = int(df[TARGET_COL].sum())
        summary["fraud_count"] = fraud_count
        summary["legit_count"] = int(len(df) - fraud_count)
        summary["fraud_rate_pct"] = round(float(df[TARGET_COL].mean() * 100), 4)

    return summary


def time_based_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    time_col: str = TIME_COL,
    id_col: str = ID_COL,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sort chronologically and split into train, validation, and test sets.

    If a split index lands in the middle of identical timestamps, we move it
    forward to the end of that timestamp block (when possible) so same-second
    transactions stay together in one split.
    """
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be in (0, 1) and sum to < 1.")

    ordered = df.sort_values([time_col, id_col], kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    if n < 3:
        raise ValueError("Need at least 3 rows to split into train, validation, and test.")

    times = ordered[time_col].to_numpy()

    def _align_boundary(idx: int, min_idx: int, max_idx: int) -> int:
        idx = max(min_idx, min(idx, max_idx))
        while idx < max_idx and times[idx] == times[idx - 1]:
            idx += 1
        return idx

    train_end = _align_boundary(int(n * train_ratio), min_idx=1, max_idx=n - 2)
    val_end = _align_boundary(int(n * (train_ratio + val_ratio)), min_idx=train_end + 1, max_idx=n - 1)

    train_df = ordered.iloc[:train_end].copy()
    val_df = ordered.iloc[train_end:val_end].copy()
    test_df = ordered.iloc[val_end:].copy()

    return train_df, val_df, test_df


def select_usable_columns(
    train_df: pd.DataFrame,
    target_col: str = TARGET_COL,
    drop_cols: Iterable[str] = (ID_COL, TIME_COL),
    max_missing_ratio: float = MAX_MISSING_RATIO,
) -> tuple[list[str], dict[str, str]]:
    """Choose usable feature columns using training data ONLY.

    Drops:
    - ID / timestamp / target columns
    - columns missing more than max_missing_ratio in train
    - constant columns (<= 1 non-null unique value in train)
    """
    excluded = set(drop_cols) | {target_col}
    keep_cols: list[str] = []
    dropped: dict[str, str] = {}

    for col in train_df.columns:
        if col in excluded:
            continue
        missing_ratio = float(train_df[col].isna().mean())
        if missing_ratio > max_missing_ratio:
            dropped[col] = f"missing_ratio={missing_ratio:.3f} > {max_missing_ratio}"
            continue
        if train_df[col].nunique(dropna=True) <= 1:
            dropped[col] = "constant_in_train"
            continue
        keep_cols.append(col)

    return keep_cols, dropped
