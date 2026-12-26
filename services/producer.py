"""Replay held-out IEEE-CIS test transactions into Kafka (NO isFraud label sent).

Example:
    python -m services.producer --limit 1000 --rate 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd

from services.features_online import build_card_proxy_single
from src.config import (
    ARTIFACTS_DIR,
    ID_COL,
    TARGET_COL,
    TIME_COL,
    TRAIN_IDENTITY_FILE,
    TRAIN_TRANSACTION_FILE,
)
from src.data import load_raw_data


def sanitize_value(val: Any) -> Any:
    """Convert pandas/numpy scalars and NaN/Inf to strict JSON-safe Python values."""
    if val is None:
        return None
    if isinstance(val, float):
        return None if (math.isnan(val) or math.isinf(val)) else val
    try:
        if pd.isna(val):
            return None
    except TypeError:
        pass
    if hasattr(val, "item"):
        py_val = val.item()
        if isinstance(py_val, float) and (math.isnan(py_val) or math.isinf(py_val)):
            return None
        return py_val
    return val


def build_kafka_payload(row_dict: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Strip isFraud and sanitize one transaction row for Kafka publishing."""
    cleaned = {k: sanitize_value(v) for k, v in row_dict.items() if k != TARGET_COL}
    card_proxy = build_card_proxy_single(cleaned)
    return card_proxy, cleaned


def load_test_slice(limit: int | None = None, artifacts_dir: Path | None = None) -> pd.DataFrame:
    """Load strictly held-out test rows (TransactionDT >= test_min_dt) sorted by time."""
    meta_path = Path(artifacts_dir or os.getenv("ARTIFACTS_DIR", str(ARTIFACTS_DIR))) / "feature_metadata.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    test_min_dt = float(metadata["time_boundaries"]["test_min_dt"])

    df = load_raw_data(TRAIN_TRANSACTION_FILE, TRAIN_IDENTITY_FILE)
    test_df = df[df[TIME_COL] >= test_min_dt].sort_values([TIME_COL, ID_COL], kind="mergesort")
    if limit is not None and limit > 0:
        test_df = test_df.head(limit)
    return test_df.reset_index(drop=True)


def run_producer(
    bootstrap_servers: str,
    topic: str,
    limit: int | None,
    rate: float,
) -> None:
    from kafka import KafkaProducer

    print(f"Loading held-out test transactions (limit={limit})...", flush=True)
    test_df = load_test_slice(limit=limit)
    print(f"Prepared {len(test_df):,} test rows (stripping {TARGET_COL}).", flush=True)

    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers.split(","),
        key_serializer=lambda k: k.encode("utf-8"),
        value_serializer=lambda v: json.dumps(v, allow_nan=False).encode("utf-8"),
        linger_ms=5,
    )

    interval = (1.0 / rate) if rate > 0 else 0.0
    t_start = time.perf_counter()
    sent = 0

    for row in test_df.to_dict(orient="records"):
        key, payload = build_kafka_payload(row)
        producer.send(topic, key=key, value=payload)
        sent += 1
        if interval > 0:
            time.sleep(interval)
        if sent % 250 == 0:
            elapsed = time.perf_counter() - t_start
            print(f"  Sent {sent:,}/{len(test_df):,} ({sent / max(elapsed, 1e-6):.1f} tx/s)", flush=True)

    producer.flush()
    producer.close()
    elapsed = time.perf_counter() - t_start
    print(f"Done. Published {sent:,} messages to '{topic}' in {elapsed:.2f}s ({sent / max(elapsed, 1e-6):.1f} tx/s).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay held-out IEEE-CIS test rows to Kafka")
    parser.add_argument("--bootstrap-servers", default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"))
    parser.add_argument("--topic", default=os.getenv("KAFKA_TOPIC", "transactions.raw"))
    parser.add_argument("--limit", type=int, default=1000, help="Number of test rows to send (0 = all)")
    parser.add_argument("--rate", type=float, default=0.0, help="Target tx/sec (0 = max speed)")
    args = parser.parse_args()

    limit = args.limit if args.limit > 0 else None
    run_producer(args.bootstrap_servers, args.topic, limit, args.rate)


if __name__ == "__main__":
    main()
