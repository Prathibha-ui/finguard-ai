"""Online past-only feature builder matching Phase 1 (prevents training-serving skew).

Uses the exact same card_proxy = f"{card1}_{addr1}" and same-timestamp buffering
logic as src/features.py so offline training and online serving produce matching
behavioral features.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.config import AMT_COL, TIME_COL, VELOCITY_WINDOWS


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def build_card_proxy_single(raw_tx: dict[str, Any]) -> str:
    """Create card_proxy for a single transaction dict, matching pandas str behavior."""
    card1 = raw_tx.get("card1")
    addr1 = raw_tx.get("addr1")
    card_str = "NA" if _is_missing(card1) else str(card1)
    addr_str = "NA" if _is_missing(addr1) else str(addr1)
    return f"{card_str}_{addr_str}"


@dataclass
class _ProxyHistory:
    prior_count: int = 0
    prior_sum: float = 0.0
    last_time: float | None = None
    times_1h: deque = field(default_factory=deque)
    times_24h: deque = field(default_factory=deque)


class OnlineProxyState:
    """Thread-safe (caller-locked) rolling state for past-only features."""

    def __init__(self) -> None:
        self._histories: dict[str, _ProxyHistory] = {}
        self._pending_updates: list[tuple[str, float, float]] = []
        self._current_batch_time: float | None = None
        self._win_1h = VELOCITY_WINDOWS["1h"]
        self._win_24h = VELOCITY_WINDOWS["24h"]

    def _prune_deque(self, window: deque, current_time: float, max_age_seconds: int) -> None:
        cutoff = current_time - max_age_seconds
        while window and window[0] < cutoff:
            window.popleft()

    def _flush_pending(self) -> None:
        for p_key, p_time, p_amt in self._pending_updates:
            h = self._histories.get(p_key)
            if h is None:
                h = _ProxyHistory()
                self._histories[p_key] = h
            h.prior_count += 1
            h.prior_sum += p_amt
            h.last_time = p_time
            h.times_1h.append(p_time)
            h.times_24h.append(p_time)
        self._pending_updates.clear()

    def compute_and_record(self, card_proxy: str, tx_time: float, tx_amt: float) -> dict[str, float]:
        """Return strictly past-only features, then buffer the current event.

        Same-timestamp events are buffered until tx_time strictly advances, so
        concurrent same-second transactions never leak into one another.
        """
        if self._current_batch_time is None:
            self._current_batch_time = tx_time
        elif tx_time > self._current_batch_time:
            self._flush_pending()
            self._current_batch_time = tx_time

        feats = {
            "tx_count_prior": 0.0,
            "tx_count_1h": 0.0,
            "tx_count_24h": 0.0,
            "time_since_prev_tx": float("nan"),
            "amt_ratio_to_prev_mean": float("nan"),
            "amt_diff_from_prev_mean": float("nan"),
        }

        h = self._histories.get(card_proxy)
        if h is not None:
            self._prune_deque(h.times_1h, tx_time, self._win_1h)
            self._prune_deque(h.times_24h, tx_time, self._win_24h)

            feats["tx_count_prior"] = float(h.prior_count)
            feats["tx_count_1h"] = float(len(h.times_1h))
            feats["tx_count_24h"] = float(len(h.times_24h))
            if h.last_time is not None:
                feats["time_since_prev_tx"] = float(tx_time - h.last_time)

            prev_mean = h.prior_sum / h.prior_count
            feats["amt_diff_from_prev_mean"] = float(tx_amt - prev_mean)
            if prev_mean > 0:
                feats["amt_ratio_to_prev_mean"] = float(tx_amt / prev_mean)

        if np.isfinite(tx_time) and np.isfinite(tx_amt):
            self._pending_updates.append((card_proxy, tx_time, tx_amt))

        return feats


def build_online_feature_row(
    raw_tx: dict[str, Any],
    proxy_state: OnlineProxyState,
    feature_columns: list[str],
    cat_columns: list[str],
    freq_maps: dict[str, dict[str, float]],
) -> tuple[str, pd.DataFrame]:
    """Convert one raw transaction dict into (card_proxy, 1-row float32 DataFrame)."""
    tx_time = float(raw_tx[TIME_COL])
    tx_amt = float(raw_tx[AMT_COL])
    card_proxy = build_card_proxy_single(raw_tx)

    past_feats = proxy_state.compute_and_record(card_proxy, tx_time, tx_amt)

    # Stateless features matching src/features.py
    has_identity = int(any(k.startswith("id_") and not _is_missing(v) for k, v in raw_tx.items()))
    p_email = raw_tx.get("P_emaildomain")
    r_email = raw_tx.get("R_emaildomain")
    email_match = int(not _is_missing(p_email) and not _is_missing(r_email) and p_email == r_email)

    engineered = {
        "hour_of_day": float((tx_time // 3600) % 24),
        "day_of_week": float((tx_time // 86400) % 7),
        "log_TransactionAmt": float(np.log1p(max(tx_amt, 0.0))),
        "amt_cents": float(tx_amt - np.floor(tx_amt)),
        "has_identity_info": float(has_identity),
        "email_domain_match": float(email_match),
        **past_feats,
    }

    cat_set = set(cat_columns)
    row_values: dict[str, float] = {}
    for col in feature_columns:
        if col in engineered:
            row_values[col] = engineered[col]
        elif col in cat_set:
            val = raw_tx.get(col)
            if _is_missing(val):
                row_values[col] = float("nan")
            else:
                row_values[col] = float(freq_maps.get(col, {}).get(str(val), 0.0))
        else:
            val = raw_tx.get(col)
            row_values[col] = float("nan") if _is_missing(val) else float(val)

    return card_proxy, pd.DataFrame([row_values], columns=feature_columns, dtype=np.float32)
