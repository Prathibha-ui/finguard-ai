"""FinGuard AI — Streamlit analyst alerts dashboard (Phase 2).

Reads strictly from FastAPI (never connects to PostgreSQL directly).
"""

from __future__ import annotations

import os
import time

import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="FinGuard AI — Fraud Alerts", layout="wide")
st.title("FinGuard AI — Real-Time Fraud Alerts")
st.caption("Phase 2 live scoring console · Labels (`isFraud`) are never sent to the scoring pipeline.")


def _get(path: str, params: dict | None = None):
    with httpx.Client(timeout=10.0) as client:
        r = client.get(f"{API_URL}{path}", params=params)
        r.raise_for_status()
        return r.json()


def _post(path: str, payload: dict):
    with httpx.Client(timeout=10.0) as client:
        r = client.post(f"{API_URL}{path}", json=payload)
        r.raise_for_status()
        return r.json()


with st.sidebar:
    st.subheader("Controls")
    status_filter = st.selectbox(
        "Alert status",
        ["pending", "all", "confirmed_fraud", "false_positive", "needs_review"],
        index=0,
    )
    limit = st.slider("Max alerts shown", min_value=10, max_value=200, value=50, step=10)
    auto_refresh = st.checkbox("Auto-refresh every 5s", value=False)
    if st.button("Refresh now"):
        st.rerun()

try:
    stats = _get("/stats")
except Exception as exc:
    st.error(f"Could not reach FastAPI at `{API_URL}`: {exc}")
    st.stop()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Transactions Scored", f"{stats['total_scored']:,}")
c2.metric("Alerts Raised", f"{stats['total_alerts']:,}", f"{stats['alert_rate_pct']}%")
c3.metric("p50 Latency", f"{stats['p50_latency_ms']:.1f} ms")
c4.metric("p95 Latency", f"{stats['p95_latency_ms']:.1f} ms")
c5.metric("Pending Reviews", f"{stats['alert_status_counts']['pending']:,}")

st.divider()

fb_counts = stats["alert_status_counts"]
st.write(
    f"**Feedback summary:** Pending `{fb_counts['pending']}` · "
    f"Confirmed fraud `{fb_counts['confirmed_fraud']}` · "
    f"False positives `{fb_counts['false_positive']}` · "
    f"Needs review `{fb_counts['needs_review']}`"
)

alerts_resp = _get("/alerts", params={"status": status_filter, "limit": limit})
alerts = alerts_resp["alerts"]

if not alerts:
    st.info(f"No alerts found with status = `{status_filter}`.")
else:
    table_rows = [
        {
            "transaction_id": a["transaction_id"],
            "fraud_prob": round(float(a["fraud_prob"]), 4),
            "amount_usd": round(float(a["transaction_amt"]), 2),
            "card_proxy": a["card_proxy"],
            "product_cd": a.get("product_cd"),
            "status": a["status"],
            "latency_ms": round(float(a["latency_ms"]), 1),
        }
        for a in alerts
    ]
    st.subheader(f"Alerts Queue ({len(alerts)})")
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.subheader("Inspect Alert & Submit Analyst Feedback")
    tx_ids = [a["transaction_id"] for a in alerts]
    selected_id = st.selectbox("Select Transaction ID", tx_ids)
    selected = next(a for a in alerts if a["transaction_id"] == selected_id)

    left, right = st.columns([3, 2])
    with left:
        st.markdown(
            f"**Transaction `{selected['transaction_id']}`** · "
            f"Fraud probability: **`{selected['fraud_prob']:.4f}`** (threshold `{selected['threshold_used']:.2f}`) · "
            f"Amount: **`${selected['transaction_amt']:,.2f}`** · "
            f"Proxy: `{selected['card_proxy']}`"
        )
        reasons = selected.get("top_reasons") or []
        if reasons:
            reason_rows = [
                {
                    "Feature": r["feature"],
                    "Visibility": "ANONYMISED" if r["is_anonymised"] else "INTERPRETABLE",
                    "Value": r["value"],
                    "SHAP": r["shap_value"],
                    "Direction": r["direction"],
                    "Note": r["feature_note"],
                }
                for r in reasons
            ]
            st.dataframe(pd.DataFrame(reason_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("No SHAP reasons stored for this transaction.")

    with right:
        with st.form("feedback_form"):
            decision = st.radio(
                "Analyst decision",
                ["confirmed_fraud", "false_positive", "needs_review"],
                horizontal=True,
            )
            note = st.text_area("Analyst note (optional)", placeholder="Short reason for your decision...")
            submitted = st.form_submit_button("Save feedback")
            if submitted:
                _post(
                    f"/alerts/{selected['transaction_id']}/feedback",
                    {"decision": decision, "analyst_note": note or None},
                )
                st.success(f"Saved `{decision}` for transaction `{selected['transaction_id']}`.")
                time.sleep(0.5)
                st.rerun()

if auto_refresh:
    time.sleep(5)
    st.rerun()
