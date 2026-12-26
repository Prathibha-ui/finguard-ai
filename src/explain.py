"""SHAP explainability wrapper with explicit anonymised-feature tagging.

IEEE-CIS includes many anonymised columns (V1-V339, C1-C14, D1-D15, M1-M9,
card1-card6, addr1-addr2, id_01-id_38). In interviews and analyst alerts, we
should always state clearly when a top SHAP reason is anonymised rather than
guessing what it means.
"""

from __future__ import annotations

import re

from typing import Any

import numpy as np
import pandas as pd

INTERPRETABLE_NOTES = {
    "TransactionAmt": "Transaction amount in USD",
    "log_TransactionAmt": "Log-transformed transaction amount",
    "amt_cents": "Fractional cents of the amount",
    "hour_of_day": "Relative hour of day derived from TransactionDT (calendar date unknown)",
    "day_of_week": "Relative day of week derived from TransactionDT (calendar date unknown)",
    "has_identity_info": "Whether identity/device metadata was attached (1=yes, 0=no)",
    "email_domain_match": "Whether purchaser and recipient email domains match",
    "tx_count_prior": "Number of strictly earlier transactions for this card+addr proxy",
    "tx_count_1h": "Earlier transactions for this proxy in the previous 1 hour",
    "tx_count_24h": "Earlier transactions for this proxy in the previous 24 hours",
    "time_since_prev_tx": "Seconds since the previous transaction for this proxy",
    "amt_ratio_to_prev_mean": "Current amount divided by this proxy's prior average amount",
    "amt_diff_from_prev_mean": "Current amount minus this proxy's prior average amount",
    "ProductCD": "Product code for the transaction",
    "P_emaildomain": "Purchaser email domain (frequency-encoded)",
    "R_emaildomain": "Recipient email domain (frequency-encoded)",
    "DeviceType": "Device type (e.g., desktop/mobile, frequency-encoded)",
    "DeviceInfo": "Device description string (frequency-encoded)",
    "dist1": "Anonymised/unspecified distance metric (units not disclosed)",
    "dist2": "Anonymised/unspecified distance metric (units not disclosed)",
}

_ANONYMISED_PATTERNS = [
    (re.compile(r"^V\d+$"), "Anonymised Vesta engineered feature (exact meaning undisclosed)"),
    (re.compile(r"^C\d+$"), "Anonymised count feature (exact counting rule undisclosed)"),
    (re.compile(r"^D\d+$"), "Anonymised time-delta feature (exact reference point undisclosed)"),
    (re.compile(r"^M\d+$"), "Anonymised match flag (exact fields compared undisclosed)"),
    (re.compile(r"^card\d+$"), "Masked payment card attribute (anonymised)"),
    (re.compile(r"^addr\d+$"), "Anonymised billing region/country code"),
    (re.compile(r"^id_\d+$"), "Anonymised identity/device attribute"),
]


def describe_feature(feature_name: str) -> tuple[bool, str]:
    """Return (is_anonymised, human_note) for a feature name."""
    if feature_name in INTERPRETABLE_NOTES and feature_name not in ("dist1", "dist2"):
        return False, INTERPRETABLE_NOTES[feature_name]
    if feature_name in ("dist1", "dist2"):
        return True, INTERPRETABLE_NOTES[feature_name]

    for pattern, note in _ANONYMISED_PATTERNS:
        if pattern.match(feature_name):
            return True, note

    return True, "Unmapped/anonymised dataset feature"


def _extract_positive_class_shap(shap_values: np.ndarray) -> np.ndarray:
    """Normalize SHAP output to a 2D array (n_rows, n_features) for the fraud class."""
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        # Take positive class (index 1) if explainer returns (n_rows, n_features, 2)
        return arr[:, :, 1]
    return arr


def build_tree_explainer(model) -> Any:
    """Create a SHAP TreeExplainer for the trained XGBoost model."""
    import shap

    return shap.TreeExplainer(model)


def explain_transaction_shap(
    explainer: Any,
    row_df: pd.DataFrame,
    top_k: int = 5,
) -> list[dict]:
    """Return the top_k SHAP reasons for a single transaction row."""
    if len(row_df) != 1:
        raise ValueError(f"Expected a single-row DataFrame, got {len(row_df)} rows.")

    raw_vals = explainer.shap_values(row_df)
    vals = _extract_positive_class_shap(raw_vals)[0]
    feature_names = list(row_df.columns)
    row_values = row_df.iloc[0]

    ranked_indices = np.argsort(np.abs(vals))[::-1][:top_k]
    reasons: list[dict] = []
    for idx in ranked_indices:
        fname = feature_names[idx]
        sval = float(vals[idx])
        fval = row_values[fname]
        is_anon, note = describe_feature(fname)
        reasons.append(
            {
                "feature": fname,
                "value": None if pd.isna(fval) else float(fval),
                "shap_value": round(sval, 5),
                "direction": "increases_fraud_risk" if sval >= 0 else "decreases_fraud_risk",
                "is_anonymised": is_anon,
                "feature_note": note,
            }
        )
    return reasons


def get_global_shap_importance(
    explainer: Any,
    sample_df: pd.DataFrame,
    top_k: int = 20,
) -> pd.DataFrame:
    """Compute mean |SHAP| per feature on a sample and tag anonymised columns."""
    raw_vals = explainer.shap_values(sample_df)
    vals = _extract_positive_class_shap(raw_vals)
    mean_abs = np.mean(np.abs(vals), axis=0)

    rows = []
    for fname, importance in zip(sample_df.columns, mean_abs):
        is_anon, note = describe_feature(fname)
        rows.append(
            {
                "feature": fname,
                "mean_abs_shap": float(importance),
                "is_anonymised": is_anon,
                "feature_note": note,
            }
        )

    out = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).head(top_k)
    return out.reset_index(drop=True)
