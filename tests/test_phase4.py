"""Unit tests for Phase 4 PSI drift checks and Prometheus /metrics exposition."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from services.api.main import create_app
from services.metrics import PrometheusMetrics
from src.drift import calculate_psi, classify_psi, compute_drift_report
from tests.test_phase2 import FakeRepo, _tiny_bundle


def test_psi_identical_and_shifted_distributions() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=0.0, scale=1.0, size=2000)
    same = rng.normal(loc=0.0, scale=1.0, size=2000)
    shifted = rng.normal(loc=2.0, scale=1.0, size=2000)

    psi_same = calculate_psi(ref, same)
    psi_shifted = calculate_psi(ref, shifted)

    assert psi_same < 0.10
    assert classify_psi(psi_same) == "stable"
    assert psi_shifted >= 0.25
    assert classify_psi(psi_shifted) == "significant_drift"


def test_compute_drift_report_handles_nans_and_constants() -> None:
    train_df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, np.nan], "const": [5.0] * 5})
    val_df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, np.nan], "const": [5.0] * 5})
    test_df = pd.DataFrame({"a": [10.0, 11.0, 12.0, 13.0, 14.0], "const": [5.0] * 5})

    report = compute_drift_report(train_df, val_df, test_df, ["a", "const"])
    assert report["summary"]["total_checked"] == 2
    by_feat = {r["feature"]: r for r in report["features"]}
    assert by_feat["const"]["psi_train_vs_test"] == 0.0
    assert by_feat["a"]["psi_train_vs_test"] > 0.25


def test_prometheus_metrics_endpoint_updates_after_score() -> None:
    app = create_app(bundle=_tiny_bundle(threshold=0.5), repo=FakeRepo())
    client = TestClient(app)

    r_score = client.post(
        "/score",
        json={"TransactionID": 10, "TransactionDT": 100.0, "TransactionAmt": 280.0, "card1": 1, "addr1": 2, "V1": 1.0},
    )
    assert r_score.status_code == 200

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert "text/plain" in r_metrics.headers["content-type"]
    text = r_metrics.text
    assert "finguard_requests_total 1" in text
    assert "finguard_alerts_total 1" in text
    assert "finguard_score_latency_ms_count 1" in text


def test_metrics_renderer_includes_drift_json(tmp_path) -> None:
    drift_file = tmp_path / "phase4_drift.json"
    drift_file.write_text(
        '{"features":[{"feature":"TransactionAmt","psi_train_vs_val":0.02,"psi_train_vs_test":0.15}]}',
        encoding="utf-8",
    )
    m = PrometheusMetrics(drift_report_path=drift_file)
    out = m.render_prometheus()
    assert 'finguard_feature_drift_psi{feature="TransactionAmt",split="test"} 0.15' in out
