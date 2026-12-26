"""FastAPI real-time fraud scoring API for FinGuard AI (Phase 2).

Loads Phase 1 artifacts once at startup, computes past-only features online,
scores with XGBoost, generates SHAP reasons ONLY on flagged alerts (for speed),
and stores everything (without true labels) in PostgreSQL.
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field
from xgboost import XGBClassifier

from services.db import PostgresRepository
from services.features_online import OnlineProxyState, build_online_feature_row
from services.metrics import PrometheusMetrics
from src.config import AMT_COL, ARTIFACTS_DIR, ID_COL, TARGET_COL, TIME_COL
from src.explain import build_tree_explainer, explain_transaction_shap


class ScoreRequest(BaseModel):
    """Raw IEEE-CIS transaction payload (extra raw columns accepted; isFraud ignored)."""

    model_config = ConfigDict(extra="allow")

    TransactionID: int
    TransactionDT: float
    TransactionAmt: float


class FeedbackRequest(BaseModel):
    decision: Literal["confirmed_fraud", "false_positive", "needs_review"]
    analyst_note: str | None = Field(default=None, max_length=1000)


class ModelBundle:
    """Container for loaded Phase 1 model, metadata, encoder maps, and SHAP explainer."""

    def __init__(self, model: Any, explainer: Any, metadata: dict[str, Any], freq_maps: dict[str, dict[str, float]]) -> None:
        self.model = model
        self.explainer = explainer
        self.metadata = metadata
        self.freq_maps = freq_maps
        self.feature_columns: list[str] = metadata["feature_columns"]
        self.cat_columns: list[str] = metadata["categorical_columns"]
        self.threshold: float = float(metadata["threshold"])


def load_phase1_artifacts(artifacts_dir: Path | None = None) -> ModelBundle:
    base = Path(artifacts_dir or os.getenv("ARTIFACTS_DIR", str(ARTIFACTS_DIR)))
    with open(base / "feature_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(base / "freq_encoder.json", "r", encoding="utf-8") as f:
        freq_maps = json.load(f)

    model = XGBClassifier()
    model.load_model(base / "xgb_model.json")
    explainer = build_tree_explainer(model)
    return ModelBundle(model=model, explainer=explainer, metadata=metadata, freq_maps=freq_maps)


def create_app(bundle: ModelBundle | None = None, repo: Any | None = None) -> FastAPI:
    """App factory so unit tests can inject lightweight fakes cleanly."""
    state_lock = threading.Lock()
    proxy_state = OnlineProxyState()
    drift_path = Path(os.getenv("ARTIFACTS_DIR", str(ARTIFACTS_DIR))) / "phase4_drift.json"
    metrics = PrometheusMetrics(drift_report_path=drift_path)
    state = {
        "bundle": bundle,
        "repo": repo or PostgresRepository(),
    }

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if state["bundle"] is None:
            state["bundle"] = load_phase1_artifacts()
        yield

    app = FastAPI(title="FinGuard AI Scoring API", version="0.2.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, Any]:
        db_ok = state["repo"].ping()
        model_ok = state["bundle"] is not None
        return {
            "status": "ok" if (db_ok and model_ok) else "degraded",
            "model_loaded": model_ok,
            "db_connected": db_ok,
            "threshold": state["bundle"].threshold if model_ok else None,
        }

    @app.post("/score")
    def score_transaction(payload: ScoreRequest) -> dict[str, Any]:
        t_start = time.perf_counter()
        active_bundle: ModelBundle | None = state["bundle"]
        if active_bundle is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        # Defense in depth: strip any ground-truth label even if a caller accidentally sends it.
        raw_tx = payload.model_dump()
        raw_tx.pop(TARGET_COL, None)

        with state_lock:
            card_proxy, feature_row = build_online_feature_row(
                raw_tx=raw_tx,
                proxy_state=proxy_state,
                feature_columns=active_bundle.feature_columns,
                cat_columns=active_bundle.cat_columns,
                freq_maps=active_bundle.freq_maps,
            )

        fraud_prob = float(active_bundle.model.predict_proba(feature_row)[0, 1])
        is_alert = fraud_prob >= active_bundle.threshold

        # Compute SHAP only on flagged alerts to keep p50 latency low.
        top_reasons = None
        if is_alert:
            top_reasons = explain_transaction_shap(active_bundle.explainer, feature_row, top_k=5)

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        metrics.observe_score(latency_ms=latency_ms, fraud_prob=fraud_prob, is_alert=is_alert)

        # Store a compact snapshot of raw fields (without isFraud) for Phase 3 lookups.
        snapshot_keys = [
            ID_COL, TIME_COL, AMT_COL, "ProductCD", "card1", "card2", "card4", "card6",
            "addr1", "addr2", "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo",
        ]
        compact_raw = {k: raw_tx.get(k) for k in snapshot_keys if k in raw_tx}
        compact_raw["tx_count_prior"] = float(feature_row["tx_count_prior"].iloc[0]) if "tx_count_prior" in feature_row else 0.0
        compact_raw["tx_count_1h"] = float(feature_row["tx_count_1h"].iloc[0]) if "tx_count_1h" in feature_row else 0.0
        compact_raw["tx_count_24h"] = float(feature_row["tx_count_24h"].iloc[0]) if "tx_count_24h" in feature_row else 0.0

        record = {
            "transaction_id": int(raw_tx[ID_COL]),
            "transaction_dt": float(raw_tx[TIME_COL]),
            "card_proxy": card_proxy,
            "transaction_amt": float(raw_tx[AMT_COL]),
            "product_cd": raw_tx.get("ProductCD"),
            "fraud_prob": round(fraud_prob, 6),
            "is_alert": is_alert,
            "threshold_used": active_bundle.threshold,
            "latency_ms": round(latency_ms, 3),
            "top_reasons": top_reasons,
            "raw_features": compact_raw,
        }
        state["repo"].save_scored_transaction(record)

        return {
            "transaction_id": record["transaction_id"],
            "card_proxy": card_proxy,
            "fraud_prob": record["fraud_prob"],
            "is_alert": is_alert,
            "threshold": active_bundle.threshold,
            "latency_ms": record["latency_ms"],
            "top_reasons": top_reasons,
        }

    @app.get("/alerts")
    def list_alerts(
        status: str = Query(default="pending"),
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        alerts = state["repo"].get_alerts(status=status, limit=limit, offset=offset)
        return {"count": len(alerts), "alerts": alerts}

    @app.post("/alerts/{transaction_id}/feedback")
    def submit_feedback(transaction_id: int, body: FeedbackRequest) -> dict[str, Any]:
        try:
            saved = state["repo"].save_feedback(
                transaction_id=transaction_id,
                decision=body.decision,
                analyst_note=body.analyst_note,
            )
            return {"ok": True, "feedback": saved}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/history/{card_proxy}")
    def proxy_history(
        card_proxy: str,
        before_dt: float | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=100),
    ) -> dict[str, Any]:
        rows = state["repo"].get_history(card_proxy=card_proxy, before_dt=before_dt, limit=limit)
        return {"card_proxy": card_proxy, "count": len(rows), "transactions": rows}

    @app.get("/stats")
    def get_stats() -> dict[str, Any]:
        return state["repo"].get_stats()

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> str:
        return metrics.render_prometheus()

    return app


app = create_app()
