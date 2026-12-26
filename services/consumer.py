"""Kafka consumer worker: reads transactions.raw and posts each event to FastAPI /score."""

from __future__ import annotations

import json
import os
import time

import httpx
import numpy as np


def run_consumer() -> None:
    from kafka import KafkaConsumer

    bootstrap = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
    topic = os.getenv("KAFKA_TOPIC", "transactions.raw")
    group_id = os.getenv("KAFKA_GROUP_ID", "finguard-scorer")
    api_url = os.getenv("API_URL", "http://api:8000").rstrip("/")

    print(f"Connecting consumer to {bootstrap}, topic={topic}, api={api_url}...", flush=True)

    consumer = KafkaConsumer(
        topic,
        bootstrap_servers=bootstrap.split(","),
        group_id=group_id,
        auto_offset_reset="earliest",
        enable_auto_commit=False,
        value_deserializer=lambda b: json.loads(b.decode("utf-8")),
    )

    latencies_ms: list[float] = []
    processed = 0
    alerts = 0
    t_first: float | None = None

    with httpx.Client(timeout=30.0) as client:
        for msg in consumer:
            if t_first is None:
                t_first = time.perf_counter()

            payload = msg.value
            t_req = time.perf_counter()
            try:
                resp = client.post(f"{api_url}/score", json=payload)
                resp.raise_for_status()
                body = resp.json()
                req_ms = (time.perf_counter() - t_req) * 1000.0
                latencies_ms.append(req_ms)
                processed += 1
                if body.get("is_alert"):
                    alerts += 1
                consumer.commit()
            except Exception as exc:
                print(f"Error scoring tx={payload.get('TransactionID')}: {exc}", flush=True)
                time.sleep(0.5)
                continue

            if processed % 250 == 0:
                elapsed = time.perf_counter() - t_first
                p50 = float(np.percentile(latencies_ms, 50))
                p95 = float(np.percentile(latencies_ms, 95))
                print(
                    f"Processed {processed:,} | alerts={alerts:,} | "
                    f"tps={processed / max(elapsed, 1e-6):.1f} | "
                    f"p50={p50:.1f}ms | p95={p95:.1f}ms",
                    flush=True,
                )


if __name__ == "__main__":
    run_consumer()
