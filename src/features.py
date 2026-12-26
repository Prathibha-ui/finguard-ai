"""Past-only feature engineering with zero future leakage.

IEEE-CIS has no customer ID, so we use a simple proxy:
    card_proxy = f"{card1}_{addr1}"

Known limits of this proxy (important for interviews):
- False merges: two different customers sharing the same bank/card code (card1)
  and billing region (addr1) get combined into one history.
- False splits: one customer traveling, moving, or switching cards appears as
  multiple separate proxies.
- Cold start: the first transaction for a proxy has no prior history
  (tx_count_prior = 0, time_since_prev_tx = NaN).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import AMT_COL, ID_COL, TIME_COL, VELOCITY_WINDOWS


ENGINEERED_FEATURES = [
    "hour_of_day",
    "day_of_week",
    "log_TransactionAmt",
    "amt_cents",
    "has_identity_info",
    "email_domain_match",
    "tx_count_prior",
    "tx_count_1h",
    "tx_count_24h",
    "time_since_prev_tx",
    "amt_ratio_to_prev_mean",
    "amt_diff_from_prev_mean",
]


def build_card_proxy(df: pd.DataFrame) -> pd.Series:
    """Create the customer proxy string from card1 and addr1."""
    card1 = df["card1"].fillna("NA").astype(str) if "card1" in df.columns else pd.Series("NA", index=df.index)
    addr1 = df["addr1"].fillna("NA").astype(str) if "addr1" in df.columns else pd.Series("NA", index=df.index)
    return card1 + "_" + addr1


@dataclass
class _ProxyHistory:
    """Running past-only statistics for a single card_proxy."""

    prior_count: int = 0
    prior_sum: float = 0.0
    last_time: float | None = None
    times_1h: deque = field(default_factory=deque)
    times_24h: deque = field(default_factory=deque)


def _prune_deque(window: deque, current_time: float, max_age_seconds: int) -> None:
    """Drop timestamps older than or equal to current_time - max_age_seconds."""
    cutoff = current_time - max_age_seconds
    while window and window[0] < cutoff:
        window.popleft()


def add_past_only_features(
    df: pd.DataFrame,
    time_col: str = TIME_COL,
    amt_col: str = AMT_COL,
    id_col: str = ID_COL,
) -> tuple[pd.DataFrame, pd.Series]:
    """Add stateless and strictly past-only behavioral features.

    Anti-leakage guarantee:
    - Rows are sorted by (time_col, id_col) ascending.
    - All transactions sharing the exact same timestamp are scored BEFORE any
      of them are added to proxy history. That way, same-second transactions
      never peek at each other's amounts or counts.
    - isFraud is never read by this function.
    """
    ordered = df.sort_values([time_col, id_col], kind="mergesort").reset_index(drop=True)
    proxies = build_card_proxy(ordered)

    n = len(ordered)
    times = ordered[time_col].to_numpy(dtype=np.float64)
    amts = ordered[amt_col].to_numpy(dtype=np.float64)
    proxy_arr = proxies.to_numpy()

    tx_count_prior = np.zeros(n, dtype=np.int32)
    tx_count_1h = np.zeros(n, dtype=np.int32)
    tx_count_24h = np.zeros(n, dtype=np.int32)
    time_since_prev_tx = np.full(n, np.nan, dtype=np.float64)
    amt_ratio_to_prev_mean = np.full(n, np.nan, dtype=np.float64)
    amt_diff_from_prev_mean = np.full(n, np.nan, dtype=np.float64)

    win_1h = VELOCITY_WINDOWS["1h"]
    win_24h = VELOCITY_WINDOWS["24h"]
    histories: dict[str, _ProxyHistory] = {}

    # Buffer same-timestamp events so they only become visible after time advances.
    pending_updates: list[tuple[str, float, float]] = []
    current_batch_time: float | None = None

    def _flush_pending() -> None:
        for p_key, p_time, p_amt in pending_updates:
            h = histories.get(p_key)
            if h is None:
                h = _ProxyHistory()
                histories[p_key] = h
            h.prior_count += 1
            h.prior_sum += p_amt
            h.last_time = p_time
            h.times_1h.append(p_time)
            h.times_24h.append(p_time)
        pending_updates.clear()

    for i in range(n):
        t = times[i]
        amt = amts[i]
        key = proxy_arr[i]

        if current_batch_time is None:
            current_batch_time = t
        elif t > current_batch_time:
            _flush_pending()
            current_batch_time = t

        h = histories.get(key)
        if h is not None:
            _prune_deque(h.times_1h, t, win_1h)
            _prune_deque(h.times_24h, t, win_24h)

            tx_count_prior[i] = h.prior_count
            tx_count_1h[i] = len(h.times_1h)
            tx_count_24h[i] = len(h.times_24h)
            if h.last_time is not None:
                time_since_prev_tx[i] = t - h.last_time

            prev_mean = h.prior_sum / h.prior_count
            amt_diff_from_prev_mean[i] = amt - prev_mean
            if prev_mean > 0:
                amt_ratio_to_prev_mean[i] = amt / prev_mean

        if np.isfinite(t) and np.isfinite(amt):
            pending_updates.append((key, t, amt))

    _flush_pending()

    # Build new columns together to avoid pandas DataFrame fragmentation warnings.
    id_cols = [c for c in ordered.columns if c.startswith("id_")]
    if id_cols:
        has_identity = ordered[id_cols].notna().any(axis=1).astype(np.int8)
    else:
        has_identity = pd.Series(0, index=ordered.index, dtype=np.int8)

    if "P_emaildomain" in ordered.columns and "R_emaildomain" in ordered.columns:
        p_email = ordered["P_emaildomain"]
        r_email = ordered["R_emaildomain"]
        email_match = (p_email.notna() & r_email.notna() & (p_email == r_email)).astype(np.int8)
    else:
        email_match = pd.Series(0, index=ordered.index, dtype=np.int8)

    new_features = pd.DataFrame(
        {
            "hour_of_day": ((ordered[time_col] // 3600) % 24).astype(np.float32),
            "day_of_week": ((ordered[time_col] // 86400) % 7).astype(np.float32),
            "log_TransactionAmt": np.log1p(np.clip(ordered[amt_col], 0, None)).astype(np.float32),
            "amt_cents": (ordered[amt_col] - np.floor(ordered[amt_col])).astype(np.float32),
            "has_identity_info": has_identity,
            "email_domain_match": email_match,
            "tx_count_prior": tx_count_prior,
            "tx_count_1h": tx_count_1h,
            "tx_count_24h": tx_count_24h,
            "time_since_prev_tx": time_since_prev_tx.astype(np.float32),
            "amt_ratio_to_prev_mean": amt_ratio_to_prev_mean.astype(np.float32),
            "amt_diff_from_prev_mean": amt_diff_from_prev_mean.astype(np.float32),
        },
        index=ordered.index,
    )

    result = pd.concat([ordered, new_features], axis=1)
    return result, proxies


class FrequencyEncoder:
    """Replace categorical values with their training-set relative frequencies.

    Fit strictly on the training split. Unseen categories in validation/test
    receive frequency 0.0. Unlike target encoding, this never touches isFraud.
    """

    def __init__(self) -> None:
        self.maps_: dict[str, dict[str, float]] = {}

    def fit(self, df: pd.DataFrame, cat_cols: list[str]) -> "FrequencyEncoder":
        self.maps_ = {}
        n = max(len(df), 1)
        for col in cat_cols:
            counts = df[col].dropna().astype(str).value_counts()
            self.maps_[col] = (counts / n).to_dict()
        return self

    def transform(self, df: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
        out = df.copy()
        for col in cat_cols:
            mapping = self.maps_.get(col, {})
            s = out[col]
            mask_na = s.isna()
            mapped = s.astype(str).map(mapping).fillna(0.0).astype(np.float32)
            mapped = mapped.mask(mask_na, np.nan)
            out[col] = mapped
        return out

    def to_dict(self) -> dict[str, dict[str, float]]:
        return self.maps_
