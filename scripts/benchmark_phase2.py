"""Benchmark Phase 2 scoring latency and throughput on real held-out test rows.

Modes:
  - direct: posts --limit real test rows directly to FastAPI POST /score
  - stats : reads live latency percentiles and counts from GET /stats (after Kafka replay)

Example:
    python -m scripts.benchmark_phase2 --mode direct --limit 500
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx
import numpy as np

from services.producer import build_kafka_payload, load_test_slice
from src.config import ARTIFACTS_DIR


def benchmark_direct(api_url: str, limit: int) -> dict:
    test_df = load_test_slice(limit=limit)
    latencies_ms: list[float] = []
    server_latencies_ms: list[float] = []
    alerts = 0

    t_start = time.perf_counter()
    with httpx.Client(timeout=30.0) as client:
        for row in test_df.to_dict(orient="records"):
            _, payload = build_kafka_payload(row)
            t_req = time.perf_counter()
            r = client.post(f"{api_url.rstrip('/')}/score", json=payload)
            r.raise_for_status()
            req_ms = (time.perf_counter() - t_req) * 1000.0
            body = r.json()
            latencies_ms.append(req_ms)
            server_latencies_ms.append(float(body["latency_ms"]))
            if body["is_alert"]:
                alerts += 1

    elapsed = time.perf_counter() - t_start
    result = {
        "mode": "direct_fastapi",
        "transactions": len(test_df),
        "alerts": alerts,
        "alert_rate_pct": round((alerts / max(len(test_df), 1)) * 100, 2),
        "elapsed_s": round(elapsed, 2),
        "throughput_tps": round(len(test_df) / max(elapsed, 1e-6), 2),
        "client_latency_ms": {
            "mean": round(float(np.mean(latencies_ms)), 2),
            "p50": round(float(np.percentile(latencies_ms, 50)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
            "p99": round(float(np.percentile(latencies_ms, 99)), 2),
        },
        "server_latency_ms": {
            "mean": round(float(np.mean(server_latencies_ms)), 2),
            "p50": round(float(np.percentile(server_latencies_ms, 50)), 2),
            "p95": round(float(np.percentile(server_latencies_ms, 95)), 2),
            "p99": round(float(np.percentile(server_latencies_ms, 99)), 2),
        },
    }
    out_path = Path(ARTIFACTS_DIR) / "phase2_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return result


def fetch_stats(api_url: str) -> dict:
    with httpx.Client(timeout=10.0) as client:
        r = client.get(f"{api_url.rstrip('/')}/stats")
        r.raise_for_status()
        data = r.json()
    print(json.dumps(data, indent=2))
    return data


def benchmark_inprocess(limit: int) -> dict:
    """Measure real XGBoost + online features + SHAP-on-alerts latency via FastAPI TestClient."""
    from fastapi.testclient import TestClient

    from services.api.main import create_app, load_phase1_artifacts

    class _NoOpRepo:
        def ping(self) -> bool:
            return True

        def save_scored_transaction(self, record: dict) -> None:
            pass

    test_df = load_test_slice(limit=limit)
    app = create_app(bundle=load_phase1_artifacts(), repo=_NoOpRepo())
    client = TestClient(app)

    latencies_ms: list[float] = []
    server_latencies_ms: list[float] = []
    alerts = 0

    t_start = time.perf_counter()
    for row in test_df.to_dict(orient="records"):
        _, payload = build_kafka_payload(row)
        t_req = time.perf_counter()
        r = client.post("/score", json=payload)
        r.raise_for_status()
        latencies_ms.append((time.perf_counter() - t_req) * 1000.0)
        body = r.json()
        server_latencies_ms.append(float(body["latency_ms"]))
        if body["is_alert"]:
            alerts += 1

    elapsed = time.perf_counter() - t_start
    result = {
        "mode": "inprocess_fastapi_no_db",
        "transactions": len(test_df),
        "alerts": alerts,
        "alert_rate_pct": round((alerts / max(len(test_df), 1)) * 100, 2),
        "elapsed_s": round(elapsed, 2),
        "throughput_tps": round(len(test_df) / max(elapsed, 1e-6), 2),
        "client_latency_ms": {
            "mean": round(float(np.mean(latencies_ms)), 2),
            "p50": round(float(np.percentile(latencies_ms, 50)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
            "p99": round(float(np.percentile(latencies_ms, 99)), 2),
        },
        "server_latency_ms": {
            "mean": round(float(np.mean(server_latencies_ms)), 2),
            "p50": round(float(np.percentile(server_latencies_ms, 50)), 2),
            "p95": round(float(np.percentile(server_latencies_ms, 95)), 2),
            "p99": round(float(np.percentile(server_latencies_ms, 99)), 2),
        },
    }
    out_path = Path(ARTIFACTS_DIR) / "phase2_benchmark_inprocess.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase 2 scoring pipeline")
    parser.add_argument("--mode", choices=["direct", "inprocess", "stats"], default="direct")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()

    if args.mode == "direct":
        benchmark_direct(args.api_url, args.limit)
    elif args.mode == "inprocess":
        benchmark_inprocess(args.limit)
    else:
        fetch_stats(args.api_url)


if __name__ == "__main__":
    main()
