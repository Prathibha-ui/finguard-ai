"""Unit tests for Phase 2 real-time scoring components (no Docker required)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from xgboost import XGBClassifier

from services.api.main import ModelBundle, create_app
from services.features_online import OnlineProxyState, build_online_feature_row
from services.producer import build_kafka_payload
from src.explain import build_tree_explainer
from src.features import add_past_only_features


class FakeRepo:
    """Tiny in-memory stand-in for PostgresRepository used only in unit tests."""

    def __init__(self) -> None:
        self.txs: dict[int, dict[str, Any]] = {}
        self.feedback: list[dict[str, Any]] = []

    def ping(self) -> bool:
        return True

    def save_scored_transaction(self, record: dict[str, Any]) -> None:
        self.txs.setdefault(int(record["transaction_id"]), dict(record))

    def get_alerts(self, status: str | None = None, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        latest_fb = {}
        for fb in self.feedback:
            latest_fb[fb["transaction_id"]] = fb
        rows = []
        for tx_id, tx in self.txs.items():
            if not tx["is_alert"]:
                continue
            fb = latest_fb.get(tx_id)
            row_status = fb["decision"] if fb else "pending"
            if status and status != "all" and row_status != status:
                continue
            rows.append({**tx, "status": row_status, "analyst_note": fb["analyst_note"] if fb else None})
        return rows[offset : offset + limit]

    def save_feedback(self, transaction_id: int, decision: str, analyst_note: str | None = None) -> dict[str, Any]:
        if transaction_id not in self.txs:
            raise ValueError("Unknown transaction_id")
        entry = {
            "id": len(self.feedback) + 1,
            "transaction_id": transaction_id,
            "decision": decision,
            "analyst_note": analyst_note,
        }
        self.feedback.append(entry)
        return entry

    def get_history(self, card_proxy: str, before_dt: float | None = None, limit: int = 20) -> list[dict[str, Any]]:
        rows = [
            tx
            for tx in self.txs.values()
            if tx["card_proxy"] == card_proxy and (before_dt is None or tx["transaction_dt"] < before_dt)
        ]
        rows.sort(key=lambda r: r["transaction_dt"], reverse=True)
        return rows[:limit]

    def get_stats(self) -> dict[str, Any]:
        total = len(self.txs)
        alerts = sum(1 for r in self.txs.values() if r["is_alert"])
        return {
            "total_scored": total,
            "total_alerts": alerts,
            "alert_rate_pct": round((alerts / total) * 100, 2) if total else 0.0,
            "p50_latency_ms": 1.0,
            "p95_latency_ms": 2.0,
            "p99_latency_ms": 3.0,
            "avg_latency_ms": 1.5,
            "alert_status_counts": {"pending": alerts, "confirmed_fraud": 0, "false_positive": 0, "needs_review": 0},
        }


def _tiny_bundle(threshold: float = 0.5) -> ModelBundle:
    cols = ["TransactionAmt", "tx_count_prior", "tx_count_1h", "V1"]
    X = pd.DataFrame(
        {
            "TransactionAmt": [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 200.0, 220.0, 250.0, 280.0, 300.0, 350.0],
            "tx_count_prior": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "tx_count_1h": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "V1": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    model = XGBClassifier(n_estimators=10, max_depth=2, learning_rate=0.3, random_state=42)
    model.fit(X, y)
    metadata = {"feature_columns": cols, "categorical_columns": [], "threshold": threshold}
    return ModelBundle(model=model, explainer=build_tree_explainer(model), metadata=metadata, freq_maps={})


def test_online_proxy_state_matches_phase1_offline() -> None:
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5],
            "TransactionDT": [100, 200, 200, 3800, 90000],
            "TransactionAmt": [50.25, 100.0, 200.0, 150.0, 300.0],
            "card1": [1000, 1000, 1000, 1000, 1000],
            "addr1": [200.0, 200.0, 200.0, 200.0, 200.0],
            "P_emaildomain": ["a.com", "a.com", "b.com", "a.com", None],
            "R_emaildomain": ["a.com", "b.com", "b.com", None, None],
            "id_01": [1.0, np.nan, 2.0, np.nan, np.nan],
        }
    )
    offline_df, _ = add_past_only_features(df)

    cols = [
        "TransactionAmt", "hour_of_day", "day_of_week", "log_TransactionAmt",
        "amt_cents", "has_identity_info", "email_domain_match",
        "tx_count_prior", "tx_count_1h", "tx_count_24h",
        "time_since_prev_tx", "amt_ratio_to_prev_mean", "amt_diff_from_prev_mean",
    ]
    state = OnlineProxyState()
    for idx, row in enumerate(df.to_dict(orient="records")):
        _, online_row = build_online_feature_row(row, state, cols, [], {})
        for c in cols:
            off_val = float(offline_df.iloc[idx][c])
            on_val = float(online_row.iloc[0][c])
            if math.isnan(off_val):
                assert math.isnan(on_val), f"Row {idx} col {c}: expected NaN, got {on_val}"
            else:
                assert on_val == pytest.approx(off_val, rel=1e-5, abs=1e-5), f"Row {idx} col {c}"


def test_producer_strips_is_fraud_and_sanitizes_nan() -> None:
    row = {
        "TransactionID": 999,
        "TransactionDT": 13200000.0,
        "TransactionAmt": 75.5,
        "card1": 1234,
        "addr1": float("nan"),
        "isFraud": 1,
    }
    key, payload = build_kafka_payload(row)
    assert key == "1234_NA"
    assert "isFraud" not in payload
    assert payload["addr1"] is None


def test_fastapi_score_alerts_feedback_and_history_flow() -> None:
    repo = FakeRepo()
    app = create_app(bundle=_tiny_bundle(threshold=0.5), repo=repo)
    client = TestClient(app)

    assert client.get("/health").json()["status"] == "ok"

    # Low-risk transaction (send accidental isFraud=1 to confirm API strips it)
    r_low = client.post(
        "/score",
        json={"TransactionID": 1, "TransactionDT": 100.0, "TransactionAmt": 15.0, "card1": 11, "addr1": 22, "V1": 0.0, "isFraud": 1},
    )
    assert r_low.status_code == 200
    assert r_low.json()["is_alert"] is False
    assert r_low.json()["top_reasons"] is None
    assert "isFraud" not in repo.txs[1]["raw_features"]

    # High-risk transaction triggers alert + SHAP reasons
    r_high = client.post(
        "/score",
        json={"TransactionID": 2, "TransactionDT": 200.0, "TransactionAmt": 280.0, "card1": 11, "addr1": 22, "V1": 1.0},
    )
    assert r_high.status_code == 200
    body_high = r_high.json()
    assert body_high["is_alert"] is True
    assert len(body_high["top_reasons"]) == 4  # only 4 features in tiny test model

    # Alerts queue shows pending alert
    alerts = client.get("/alerts?status=pending").json()
    assert alerts["count"] == 1
    assert alerts["alerts"][0]["transaction_id"] == 2

    # Submit analyst feedback
    fb = client.post(
        "/alerts/2/feedback",
        json={"decision": "confirmed_fraud", "analyst_note": "Sudden amount jump"},
    )
    assert fb.status_code == 200
    assert client.get("/alerts?status=pending").json()["count"] == 0
    assert client.get("/alerts?status=confirmed_fraud").json()["count"] == 1

    # History lookup strictly before TransactionDT=200 returns only tx 1
    hist = client.get("/history/11_22?before_dt=200").json()
    assert hist["count"] == 1
    assert hist["transactions"][0]["transaction_id"] == 1
    assert client.get("/stats").json()["total_scored"] == 2
