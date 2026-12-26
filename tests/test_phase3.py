"""Unit tests for Phase 3 investigator agent, tools, and anti-label-leakage guards."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from src.agent_tools import AgentToolContext, strip_labels
from src.explain import build_tree_explainer
from src.investigator import InvestigatorAgent, build_case_prompt, estimate_cost_usd, parse_case_note
from src.rules_rag import load_fraud_rules


class _FakeRulesRetriever:
    def __init__(self) -> None:
        self.rules = load_fraud_rules()

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        q = query.lower()
        scored = []
        for r in self.rules:
            hay = f"{r['title']} {r['category']} {r['text']}".lower()
            hits = sum(1 for tok in q.split() if tok in hay)
            scored.append((hits, r))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {"rule_id": r["rule_id"], "title": r["title"], "category": r["category"], "text": r["text"], "distance": 0.1}
            for _, r in scored[:top_k]
        ]


def _make_context() -> AgentToolContext:
    X = pd.DataFrame(
        {
            "TransactionAmt": [10.0, 20.0, 30.0, 200.0, 250.0, 300.0],
            "V1": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        }
    )
    y = np.array([0, 0, 0, 1, 1, 1])
    model = XGBClassifier(n_estimators=5, max_depth=2, random_state=42)
    model.fit(X, y)
    explainer = build_tree_explainer(model)

    history_df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "TransactionDT": [100.0, 200.0, 300.0],
            "card_proxy": ["11_22", "11_22", "11_22"],
            "TransactionAmt": [25.0, 30.0, 350.0],
            "ProductCD": ["W", "W", "C"],
            "fraud_prob": [0.05, 0.08, 0.91],
        }
    )
    return AgentToolContext(
        feature_rows={3: X.iloc[[5]]},
        history_df=history_df,
        explainer=explainer,
        rules_retriever=_FakeRulesRetriever(),
    )


def test_strip_labels_and_context_rejects_is_fraud() -> None:
    cleaned = strip_labels({"transaction_id": 1, "isFraud": 1, "true_label": 1, "amount": 50.0})
    assert cleaned == {"transaction_id": 1, "amount": 50.0}

    prompt = build_case_prompt({"transaction_id": 1, "isFraud": 1, "amount": 50.0}, threshold=0.34)
    assert "isFraud" not in prompt

    bad_df = pd.DataFrame({"TransactionID": [1], "TransactionDT": [1.0], "card_proxy": ["1_2"], "TransactionAmt": [10.0], "isFraud": [1]})
    with pytest.raises(ValueError):
        AgentToolContext(feature_rows={}, history_df=bad_df, explainer=None, rules_retriever=_FakeRulesRetriever())


def test_get_earlier_transactions_is_strictly_past_only() -> None:
    ctx = _make_context()
    res = ctx.get_earlier_transactions(card_proxy="11_22", before_dt=200.0, limit=5)
    assert res["total_prior_transactions"] == 1
    assert res["earlier_transactions"][0]["transaction_id"] == 1
    assert res["avg_prior_amount_usd"] == 25.0


def test_get_shap_reasons_marks_anonymised_features() -> None:
    ctx = _make_context()
    res = ctx.get_shap_reasons(transaction_id=3, top_k=2)
    by_feat = {r["feature"]: r for r in res["top_reasons"]}
    assert by_feat["V1"]["is_anonymised"] is True
    assert by_feat["TransactionAmt"]["is_anonymised"] is False


def test_parse_case_note_handles_markdown_fences() -> None:
    raw = '```json\n{"decision": "fraud", "confidence": "high", "summary": "Velocity burst and high score.", "evidence_used": ["RULE-001"]}\n```'
    note = parse_case_note(raw)
    assert note.decision == "fraud"
    assert note.confidence == "high"
    assert note.evidence_used == ["RULE-001"]


def test_estimate_cost_usd_calculation() -> None:
    # 1M input ($0.30) + 1M output ($2.50) on gemini-2.5-flash = $2.80
    assert estimate_cost_usd(1_000_000, 1_000_000, "gemini-2.5-flash") == pytest.approx(2.80)


def test_investigator_tool_calling_loop_with_mock_client() -> None:
    pytest.importorskip("google.genai")
    ctx = _make_context()

    turn_1_fc = SimpleNamespace(
        name="get_earlier_transactions",
        args={"card_proxy": "11_22", "before_dt": 300.0, "limit": 5},
    )
    resp_1 = SimpleNamespace(
        function_calls=[turn_1_fc],
        candidates=[SimpleNamespace(content={"role": "model", "parts": []})],
        usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20),
        text="",
    )
    resp_2 = SimpleNamespace(
        function_calls=[],
        candidates=[SimpleNamespace(content=None)],
        usage_metadata=SimpleNamespace(prompt_token_count=180, candidates_token_count=40),
        text='{"decision": "fraud", "confidence": "high", "summary": "Amount spiked vs prior average.", "evidence_used": ["RULE-002"]}',
    )

    class _FakeModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **kwargs):
            self.calls += 1
            return resp_1 if self.calls == 1 else resp_2

    fake_client = SimpleNamespace(models=_FakeModels())
    agent = InvestigatorAgent(context=ctx, threshold=0.34, client=fake_client)

    out = agent.investigate(
        {"transaction_id": 3, "card_proxy": "11_22", "transaction_dt": 300.0, "transaction_amt_usd": 350.0, "xgboost_fraud_prob": 0.91}
    )
    assert out["case_note"]["decision"] == "fraud"
    assert len(out["tool_calls"]) == 1
    assert out["tool_calls"][0]["tool"] == "get_earlier_transactions"
    assert out["input_tokens"] == 280
    assert out["output_tokens"] == 60
