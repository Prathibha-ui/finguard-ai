"""Phase 4: Population Stability Index (PSI) drift checks on real IEEE-CIS splits.

Compares the training distribution against validation and test windows on key
interpretable features, top SHAP anonymised drivers, and predicted XGBoost scores.

Run from project root:
    python -m src.drift
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.config import ARTIFACTS_DIR, TIME_COL, TRAIN_IDENTITY_FILE, TRAIN_TRANSACTION_FILE
from src.data import load_raw_data
from src.features import FrequencyEncoder, add_past_only_features

DEFAULT_DRIFT_FEATURES = [
    # Key interpretable features
    "TransactionAmt",
    "hour_of_day",
    "tx_count_prior",
    "tx_count_1h",
    "tx_count_24h",
    "amt_cents",
    "has_identity_info",
    "email_domain_match",
    # Top global SHAP anonymised features from Phase 1
    "C13",
    "C1",
    "card1",
    "card2",
    "card6",
    "D1",
    "D2",
    "V70",
    "V294",
]


def calculate_psi(
    reference: np.ndarray | pd.Series,
    current: np.ndarray | pd.Series,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays.

    Standard interpretation:
      - PSI < 0.10  : stable
      - 0.10 - 0.25 : moderate drift
      - PSI >= 0.25 : significant drift
    """
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]

    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / len(ref), eps, None)
    cur_pct = np.clip(cur_counts / len(cur), eps, None)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(psi, 0.0), 6)


def classify_psi(psi: float) -> str:
    if psi >= 0.25:
        return "significant_drift"
    if psi >= 0.10:
        return "moderate_drift"
    return "stable"


def compute_drift_report(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
) -> dict[str, Any]:
    """Compute PSI for each feature for train->val and train->test."""
    rows: list[dict[str, Any]] = []
    for col in features:
        if col not in train_df.columns:
            continue
        psi_val = calculate_psi(train_df[col], val_df[col])
        psi_test = calculate_psi(train_df[col], test_df[col])
        rows.append(
            {
                "feature": col,
                "psi_train_vs_val": psi_val,
                "status_val": classify_psi(psi_val),
                "psi_train_vs_test": psi_test,
                "status_test": classify_psi(psi_test),
            }
        )

    rows.sort(key=lambda r: r["psi_train_vs_test"], reverse=True)
    return {
        "thresholds": {"stable": "< 0.10", "moderate_drift": "0.10 - 0.25", "significant_drift": ">= 0.25"},
        "features": rows,
        "summary": {
            "total_checked": len(rows),
            "significant_drift_test": sum(1 for r in rows if r["status_test"] == "significant_drift"),
            "moderate_drift_test": sum(1 for r in rows if r["status_test"] == "moderate_drift"),
            "stable_test": sum(1 for r in rows if r["status_test"] == "stable"),
        },
    }


def main() -> None:
    print("1) Loading Phase 1 artifacts and real IEEE-CIS data...", flush=True)
    with open(ARTIFACTS_DIR / "feature_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(ARTIFACTS_DIR / "freq_encoder.json", "r", encoding="utf-8") as f:
        freq_maps = json.load(f)

    feature_cols: list[str] = metadata["feature_columns"]
    cat_cols: list[str] = metadata["categorical_columns"]
    train_max_dt = float(metadata["time_boundaries"]["train_max_dt"])
    val_min_dt = float(metadata["time_boundaries"]["val_min_dt"])
    val_max_dt = float(metadata["time_boundaries"]["val_max_dt"])
    test_min_dt = float(metadata["time_boundaries"]["test_min_dt"])

    raw_df = load_raw_data(TRAIN_TRANSACTION_FILE, TRAIN_IDENTITY_FILE)
    featured_df, _ = add_past_only_features(raw_df)

    train_df = featured_df[featured_df[TIME_COL] <= train_max_dt].copy()
    val_df = featured_df[(featured_df[TIME_COL] >= val_min_dt) & (featured_df[TIME_COL] <= val_max_dt)].copy()
    test_df = featured_df[featured_df[TIME_COL] >= test_min_dt].copy()

    print("2) Computing XGBoost predicted-score drift (fraud_prob)...", flush=True)
    freq_enc = FrequencyEncoder()
    freq_enc.maps_ = freq_maps
    model = XGBClassifier()
    model.load_model(ARTIFACTS_DIR / "xgb_model.json")

    train_probs = model.predict_proba(freq_enc.transform(train_df[feature_cols], cat_cols).astype(np.float32))[:, 1]
    val_probs = model.predict_proba(freq_enc.transform(val_df[feature_cols], cat_cols).astype(np.float32))[:, 1]
    test_probs = model.predict_proba(freq_enc.transform(test_df[feature_cols], cat_cols).astype(np.float32))[:, 1]

    # Attach encoded numeric columns for any categorical in DEFAULT_DRIFT_FEATURES (e.g., card6)
    train_eval = pd.concat([train_df.reset_index(drop=True), pd.Series(train_probs, name="fraud_prob")], axis=1)
    val_eval = pd.concat([val_df.reset_index(drop=True), pd.Series(val_probs, name="fraud_prob")], axis=1)
    test_eval = pd.concat([test_df.reset_index(drop=True), pd.Series(test_probs, name="fraud_prob")], axis=1)

    for col in DEFAULT_DRIFT_FEATURES:
        if col in cat_cols and col in train_eval.columns:
            train_eval[col] = freq_enc.transform(train_eval[[col]], [col])[col]
            val_eval[col] = freq_enc.transform(val_eval[[col]], [col])[col]
            test_eval[col] = freq_enc.transform(test_eval[[col]], [col])[col]

    report = compute_drift_report(train_eval, val_eval, test_eval, ["fraud_prob"] + DEFAULT_DRIFT_FEATURES)
    report["mean_predicted_prob"] = {
        "train": round(float(np.mean(train_probs)), 5),
        "val": round(float(np.mean(val_probs)), 5),
        "test": round(float(np.mean(test_probs)), 5),
    }

    out_path = Path(ARTIFACTS_DIR) / "phase4_drift.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== Phase 4 PSI Drift Report ===")
    print(json.dumps(report, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
