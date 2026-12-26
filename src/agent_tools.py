"""Tool implementations for the Phase 3 Gemini investigator agent.

Strict rule: NO ground-truth label (`isFraud` / `true_label`) may ever enter
this module's memory, return payloads, or tool outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.config import ID_COL, TARGET_COL, TIME_COL
from src.explain import explain_transaction_shap

FORBIDDEN_LABEL_KEYS = {TARGET_COL, "true_label", "label", "is_fraud"}


def strip_labels(record: dict[str, Any]) -> dict[str, Any]:
    """Defensively remove any ground-truth label keys from a dict."""
    return {k: v for k, v in record.items() if k not in FORBIDDEN_LABEL_KEYS}


@dataclass
class AgentToolContext:
    """Label-free lookup store used by the investigator agent's 3 tools."""

    # Map TransactionID -> 1-row feature DataFrame (XGBoost input columns, no target)
    feature_rows: dict[int, pd.DataFrame]
    # Compact metadata DataFrame (NO isFraud column) sorted by TransactionDT ascending
    history_df: pd.DataFrame
    # SHAP TreeExplainer for the Phase 1 XGBoost model
    explainer: Any
    # Chroma RAG retriever (or compatible object with .search(query, top_k))
    rules_retriever: Any

    def __post_init__(self) -> None:
        forbidden_present = FORBIDDEN_LABEL_KEYS.intersection(self.history_df.columns)
        if forbidden_present:
            raise ValueError(f"Forbidden label columns passed to AgentToolContext: {forbidden_present}")

    def get_earlier_transactions(
        self,
        card_proxy: str,
        before_dt: float,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Look up strictly earlier transactions for the same card_proxy.

        Guarantees no future leakage (`TransactionDT < before_dt`) and never
        returns ground-truth labels.
        """
        k = max(1, min(int(limit), 25))
        subset = self.history_df[
            (self.history_df["card_proxy"] == str(card_proxy))
            & (self.history_df[TIME_COL] < float(before_dt))
        ].sort_values(TIME_COL, ascending=False)

        total_prior = int(len(subset))
        recent = subset.head(k)

        transactions = []
        for row in recent.to_dict(orient="records"):
            clean = strip_labels(row)
            transactions.append(
                {
                    "transaction_id": int(clean[ID_COL]),
                    "transaction_dt": float(clean[TIME_COL]),
                    "seconds_before_current": round(float(before_dt) - float(clean[TIME_COL]), 1),
                    "transaction_amt": round(float(clean["TransactionAmt"]), 2),
                    "product_cd": clean.get("ProductCD"),
                    "fraud_prob": round(float(clean["fraud_prob"]), 4) if "fraud_prob" in clean and pd.notna(clean["fraud_prob"]) else None,
                }
            )

        avg_prior_amt = round(float(subset["TransactionAmt"].mean()), 2) if total_prior > 0 else None
        return {
            "card_proxy": str(card_proxy),
            "total_prior_transactions": total_prior,
            "avg_prior_amount_usd": avg_prior_amt,
            "returned_count": len(transactions),
            "earlier_transactions": transactions,
        }

    def get_shap_reasons(self, transaction_id: int, top_k: int = 6) -> dict[str, Any]:
        """Return top SHAP feature contributions with explicit anonymised tags."""
        tx_id = int(transaction_id)
        row_df = self.feature_rows.get(tx_id)
        if row_df is None:
            return {"transaction_id": tx_id, "error": "Transaction features not found."}

        k = max(1, min(int(top_k), 12))
        reasons = explain_transaction_shap(self.explainer, row_df, top_k=k)
        return {
            "transaction_id": tx_id,
            "top_reasons": reasons,
        }

    def search_fraud_rules(self, query: str, top_k: int = 3) -> dict[str, Any]:
        """Search the local Chroma fraud-rules collection via RAG."""
        matches = self.rules_retriever.search(query=str(query), top_k=int(top_k))
        return {
            "query": str(query),
            "matches": matches,
        }
