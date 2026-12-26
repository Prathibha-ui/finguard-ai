"""Evaluate Phase 3 Investigator Agent vs. XGBoost alone on 50 real test cases.

Strict anti-leakage design:
- `isFraud` is stored ONLY in `ground_truth` inside this script for post-hoc grading.
- Neither the AgentToolContext nor Gemini ever receives `isFraud`.

Run (after installing google-genai, chromadb and setting GEMINI_API_KEY):
    python -m scripts.eval_phase3 --n-cases 50
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from xgboost import XGBClassifier

from src.agent_tools import AgentToolContext
from src.config import (
    ARTIFACTS_DIR,
    COST_FN,
    COST_FP,
    ID_COL,
    RANDOM_SEED,
    TARGET_COL,
    TIME_COL,
    TRAIN_IDENTITY_FILE,
    TRAIN_TRANSACTION_FILE,
)
from src.data import load_raw_data
from src.explain import build_tree_explainer
from src.features import FrequencyEncoder, add_past_only_features
from src.investigator import DEFAULT_GEMINI_MODEL, InvestigatorAgent
from src.rules_rag import FraudRulesRetriever


def _compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "total_cost_usd": round(float(fn * COST_FN + fp * COST_FP), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 3 Gemini Investigator on 50 real test cases")
    parser.add_argument("--n-cases", type=int, default=50)
    parser.add_argument("--model", default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--sleep-seconds", type=float, default=9.0, help="Pause between cases to stay under free-tier 15 RPM")
    args = parser.parse_args()

    if not os.getenv("GEMINI_API_KEY"):
        raise SystemExit(
            "GEMINI_API_KEY is not set. Export it in your terminal before running live Phase 3 evaluation."
        )

    n_fraud = args.n_cases // 2
    n_legit = args.n_cases - n_fraud

    print("1) Loading Phase 1 artifacts and test slice...", flush=True)
    with open(ARTIFACTS_DIR / "feature_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(ARTIFACTS_DIR / "freq_encoder.json", "r", encoding="utf-8") as f:
        freq_maps = json.load(f)

    feature_cols: list[str] = metadata["feature_columns"]
    cat_cols: list[str] = metadata["categorical_columns"]
    threshold: float = float(metadata["threshold"])
    test_min_dt: float = float(metadata["time_boundaries"]["test_min_dt"])

    model = XGBClassifier()
    model.load_model(ARTIFACTS_DIR / "xgb_model.json")
    explainer = build_tree_explainer(model)

    raw_df = load_raw_data(TRAIN_TRANSACTION_FILE, TRAIN_IDENTITY_FILE)
    featured_df, proxies = add_past_only_features(raw_df)
    featured_df = pd.concat([featured_df, proxies.rename("card_proxy")], axis=1)

    test_df = featured_df[featured_df[TIME_COL] >= test_min_dt].copy().reset_index(drop=True)

    # Encode features and compute XGBoost probabilities on test set
    freq_enc = FrequencyEncoder()
    freq_enc.maps_ = freq_maps
    X_test = freq_enc.transform(test_df[feature_cols], cat_cols).astype(np.float32)
    probs = model.predict_proba(X_test)[:, 1]
    test_df["fraud_prob"] = probs

    # Sample balanced real test cases (25 fraud + 25 genuine by default)
    fraud_pool = test_df[test_df[TARGET_COL] == 1]
    legit_pool = test_df[test_df[TARGET_COL] == 0]
    sampled_df = pd.concat(
        [
            fraud_pool.sample(n=n_fraud, random_state=args.seed),
            legit_pool.sample(n=n_legit, random_state=args.seed),
        ],
        axis=0,
    ).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    # Separate ground truth strictly for post-hoc grading
    ground_truth = {int(r[ID_COL]): int(r[TARGET_COL]) for r in sampled_df[[ID_COL, TARGET_COL]].to_dict(orient="records")}

    # Build strictly LABEL-FREE history table and feature_rows for the agent
    history_cols = [ID_COL, TIME_COL, "card_proxy", "TransactionAmt", "ProductCD", "fraud_prob"]
    history_df = test_df[history_cols].copy()  # NO isFraud

    feature_rows: dict[int, pd.DataFrame] = {}
    for _, row in sampled_df.iterrows():
        tx_id = int(row[ID_COL])
        orig_idx = test_df.index[test_df[ID_COL] == tx_id][0]
        feature_rows[tx_id] = X_test.iloc[[orig_idx]]

    print("2) Indexing fraud rules in ChromaDB...", flush=True)
    retriever = FraudRulesRetriever()
    context = AgentToolContext(
        feature_rows=feature_rows,
        history_df=history_df,
        explainer=explainer,
        rules_retriever=retriever,
    )
    agent = InvestigatorAgent(context=context, model_name=args.model, threshold=threshold)

    print(f"3) Running Gemini Investigator ({args.model}) on {len(sampled_df)} real test cases...", flush=True)
    y_true_list: list[int] = []
    y_model_list: list[int] = []
    y_agent_list: list[int] = []
    case_results: list[dict[str, Any]] = []
    flips_fixed = 0
    flips_broken = 0

    t_eval_start = time.perf_counter()
    for i, row in enumerate(sampled_df.to_dict(orient="records"), start=1):
        tx_id = int(row[ID_COL])
        true_y = ground_truth[tx_id]
        prob = float(row["fraud_prob"])
        model_y = int(prob >= threshold)

        tx_summary = {
            "transaction_id": tx_id,
            "card_proxy": row["card_proxy"],
            "transaction_dt": float(row[TIME_COL]),
            "transaction_amt_usd": round(float(row["TransactionAmt"]), 2),
            "product_cd": row.get("ProductCD"),
            "email_domain_match": int(row.get("email_domain_match", 0)),
            "has_identity_info": int(row.get("has_identity_info", 0)),
            "tx_count_prior": int(row.get("tx_count_prior", 0)),
            "tx_count_1h": int(row.get("tx_count_1h", 0)),
            "tx_count_24h": int(row.get("tx_count_24h", 0)),
            "amt_ratio_to_prev_mean": None if pd.isna(row.get("amt_ratio_to_prev_mean")) else round(float(row["amt_ratio_to_prev_mean"]), 3),
            "xgboost_fraud_prob": round(prob, 5),
        }

        out = agent.investigate(tx_summary)
        agent_y = 1 if out["case_note"]["decision"] == "fraud" else 0

        y_true_list.append(true_y)
        y_model_list.append(model_y)
        y_agent_list.append(agent_y)

        if agent_y != model_y:
            if agent_y == true_y:
                flips_fixed += 1
            else:
                flips_broken += 1

        case_results.append(
            {
                **out,
                "xgboost_fraud_prob": round(prob, 5),
                "model_pred": model_y,
                "agent_pred": agent_y,
                "true_label_graded_after": true_y,
            }
        )
        print(
            f"   [{i:02d}/{len(sampled_df)}] tx={tx_id} | prob={prob:.3f} | "
            f"model={model_y} agent={agent_y} | {out['elapsed_s']:.1f}s | "
            f"tools={len(out['tool_calls'])}",
            flush=True,
        )
        if i < len(sampled_df) and args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)

    total_elapsed = time.perf_counter() - t_eval_start
    y_true_arr = np.array(y_true_list)
    y_model_arr = np.array(y_model_list)
    y_agent_arr = np.array(y_agent_list)

    total_in_tok = sum(c["input_tokens"] for c in case_results)
    total_out_tok = sum(c["output_tokens"] for c in case_results)
    cost_values = [c["estimated_cost_usd"] for c in case_results if c["estimated_cost_usd"] is not None]
    total_cost = round(sum(cost_values), 6) if len(cost_values) == len(case_results) else None

    report = {
        "model_name": args.model,
        "n_cases": len(sampled_df),
        "n_fraud": n_fraud,
        "n_legit": n_legit,
        "threshold": threshold,
        "xgboost_alone": _compute_binary_metrics(y_true_arr, y_model_arr),
        "investigator_agent": _compute_binary_metrics(y_true_arr, y_agent_arr),
        "disagreements": {
            "total": flips_fixed + flips_broken,
            "agent_fixed_model_mistake": flips_fixed,
            "agent_broke_correct_model": flips_broken,
        },
        "runtime": {
            "total_elapsed_s": round(total_elapsed, 2),
            "avg_latency_s_per_case": round(float(np.mean([c["elapsed_s"] for c in case_results])), 3),
        },
        "cost_and_tokens": {
            "total_input_tokens": total_in_tok,
            "total_output_tokens": total_out_tok,
            "total_estimated_cost_usd": total_cost,
            "avg_cost_usd_per_case": round(total_cost / max(len(case_results), 1), 6) if total_cost is not None else None,
        },
        "cases": case_results,
    }

    out_path = Path(ARTIFACTS_DIR) / "phase3_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== Phase 3 Evaluation Summary ===")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))
    print(f"Saved full 50-case report to {out_path}")


if __name__ == "__main__":
    main()
