"""Phase 1 training pipeline: Logistic Regression baseline vs XGBoost.

Run from the project root:
    python -m src.train

The test split is strictly held out and evaluated ONCE using the model and
cost-optimal threshold selected on the validation split.
"""

from __future__ import annotations

import gc
import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import (
    ARTIFACTS_DIR,
    COST_FN,
    COST_FP,
    LOW_CARD_MAX_UNIQUE,
    MAX_MISSING_RATIO,
    RANDOM_SEED,
    TARGET_COL,
    TEST_RATIO,
    TIME_COL,
    TRAIN_IDENTITY_FILE,
    TRAIN_RATIO,
    TRAIN_TRANSACTION_FILE,
    VAL_RATIO,
)
from src.data import get_data_summary, load_raw_data, select_usable_columns, time_based_split
from src.explain import (
    build_tree_explainer,
    explain_transaction_shap,
    get_global_shap_importance,
)
from src.features import ENGINEERED_FEATURES, FrequencyEncoder, add_past_only_features


def compute_cost(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
) -> float:
    """Total expected business cost: missed fraud (FN) + false alarms (FP)."""
    return float(fn * cost_fn + fp * cost_fp)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
) -> dict:
    """Compute precision, recall, F1, PR-AUC, confusion matrix, and cost."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_cost_usd": round(compute_cost(tn, fp, fn, tp, cost_fn=cost_fn, cost_fp=cost_fp), 2),
    }


def find_best_threshold_by_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
    step: float = 0.01,
) -> tuple[float, float, pd.DataFrame]:
    """Sweep thresholds on validation data and return the lowest-cost cutoff."""
    thresholds = np.arange(0.01, 1.0, step)
    rows = []
    for thr in thresholds:
        m = compute_metrics(y_true, y_prob, threshold=float(thr), cost_fn=cost_fn, cost_fp=cost_fp)
        rows.append(m)

    curve_df = pd.DataFrame(rows)
    best_row = curve_df.loc[curve_df["total_cost_usd"].idxmin()]
    return float(best_row["threshold"]), float(best_row["total_cost_usd"]), curve_df


def build_logreg_pipeline(
    numeric_cols: list[str],
    low_card_cat_cols: list[str],
    random_state: int = RANDOM_SEED,
) -> Pipeline:
    """Create a leak-free scikit-learn Pipeline for the Logistic Regression baseline."""
    transformers = [
        (
            "num",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            numeric_cols,
        )
    ]
    if low_card_cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=50)),
                    ]
                ),
                low_card_cat_cols,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        [
            ("prep", preprocessor),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    solver="lbfgs",
                    tol=1e-3,
                    max_iter=300,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_xgb_model(scale_pos_weight: float, random_state: int = RANDOM_SEED) -> XGBClassifier:
    """Create the main XGBoost classifier with early stopping on PR-AUC."""
    return XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        tree_method="hist",
        random_state=random_state,
        n_jobs=-1,
    )


def run_training() -> dict:
    """Execute the full Phase 1 pipeline and save real artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    def _log(msg: str) -> None:
        elapsed = time.perf_counter() - t0
        print(f"[{elapsed:6.1f}s] {msg}", flush=True)

    _log("1) Loading raw IEEE-CIS data...")
    raw_df = load_raw_data(TRAIN_TRANSACTION_FILE, TRAIN_IDENTITY_FILE)
    eda_summary = get_data_summary(raw_df)
    _log(f"   Loaded {eda_summary['rows']:,} rows, {eda_summary['columns']} cols, fraud rate = {eda_summary['fraud_rate_pct']}%")

    _log("2) Building past-only behavioral features (no leakage, no target read)...")
    featured_df, _ = add_past_only_features(raw_df)
    del raw_df
    gc.collect()

    _log(f"3) Splitting chronologically ({TRAIN_RATIO:.0%} / {VAL_RATIO:.0%} / {TEST_RATIO:.0%})...")
    train_df, val_df, test_df = time_based_split(
        featured_df,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
    )
    del featured_df
    gc.collect()
    _log(
        f"   Train: {len(train_df):,} (fraud {train_df[TARGET_COL].mean()*100:.2f}%) | "
        f"Val: {len(val_df):,} (fraud {val_df[TARGET_COL].mean()*100:.2f}%) | "
        f"Test: {len(test_df):,} (fraud {test_df[TARGET_COL].mean()*100:.2f}%)"
    )

    # Select usable columns on TRAIN ONLY
    usable_cols, dropped_report = select_usable_columns(
        train_df,
        max_missing_ratio=MAX_MISSING_RATIO,
    )
    for feat in ENGINEERED_FEATURES:
        if feat in train_df.columns and feat not in usable_cols:
            usable_cols.append(feat)

    cat_cols = [c for c in usable_cols if not pd.api.types.is_numeric_dtype(train_df[c])]
    num_cols = [c for c in usable_cols if c not in cat_cols]
    low_card_cat_cols = [c for c in cat_cols if train_df[c].nunique(dropna=True) <= LOW_CARD_MAX_UNIQUE]

    y_train = train_df[TARGET_COL].to_numpy(dtype=int)
    y_val = val_df[TARGET_COL].to_numpy(dtype=int)
    y_test = test_df[TARGET_COL].to_numpy(dtype=int)

    _log(f"   Using {len(usable_cols)} features ({len(num_cols)} numeric, {len(cat_cols)} categorical; {len(dropped_report)} dropped).")

    # --- Baseline: Logistic Regression ---
    _log("4) Training Logistic Regression baseline...")
    logreg = build_logreg_pipeline(num_cols, low_card_cat_cols)
    logreg.fit(train_df[num_cols + low_card_cat_cols], y_train)
    val_prob_lr = logreg.predict_proba(val_df[num_cols + low_card_cat_cols])[:, 1]
    lr_val_default = compute_metrics(y_val, val_prob_lr, threshold=0.5)
    lr_best_thr, _, _ = find_best_threshold_by_cost(y_val, val_prob_lr)
    lr_val_tuned = compute_metrics(y_val, val_prob_lr, threshold=lr_best_thr)
    _log(f"   LogReg val PR-AUC={lr_val_default['pr_auc']}, cost-opt thr={lr_best_thr:.2f}, cost=${lr_val_tuned['total_cost_usd']:,.2f}")
    del logreg
    gc.collect()

    # --- Main model: XGBoost ---
    _log("5) Frequency-encoding categoricals (fit on train only) and training XGBoost...")
    freq_enc = FrequencyEncoder().fit(train_df, cat_cols)
    X_train_xgb = freq_enc.transform(train_df[usable_cols], cat_cols).astype(np.float32)
    X_val_xgb = freq_enc.transform(val_df[usable_cols], cat_cols).astype(np.float32)
    X_test_xgb = freq_enc.transform(test_df[usable_cols], cat_cols).astype(np.float32)

    pos_count = max(int(y_train.sum()), 1)
    neg_count = int(len(y_train) - pos_count)
    scale_pos_weight = neg_count / pos_count

    xgb = build_xgb_model(scale_pos_weight=scale_pos_weight)
    xgb.fit(
        X_train_xgb,
        y_train,
        eval_set=[(X_val_xgb, y_val)],
        verbose=False,
    )
    val_prob_xgb = xgb.predict_proba(X_val_xgb)[:, 1]
    xgb_val_default = compute_metrics(y_val, val_prob_xgb, threshold=0.5)
    xgb_best_thr, xgb_best_cost, cost_curve_df = find_best_threshold_by_cost(y_val, val_prob_xgb)
    xgb_val_tuned = compute_metrics(y_val, val_prob_xgb, threshold=xgb_best_thr)
    _log(
        f"   XGBoost val PR-AUC={xgb_val_default['pr_auc']}, best_iter={xgb.best_iteration}, "
        f"cost-opt thr={xgb_best_thr:.2f}, val cost=${xgb_best_cost:,.2f}"
    )

    # --- Single final evaluation on held-out TEST set ---
    _log("6) Evaluating locked XGBoost + validation threshold ONCE on test set...")
    test_prob_xgb = xgb.predict_proba(X_test_xgb)[:, 1]
    xgb_test_final = compute_metrics(y_test, test_prob_xgb, threshold=xgb_best_thr)
    _log(
        f"   TEST: PR-AUC={xgb_test_final['pr_auc']}, Precision={xgb_test_final['precision']}, "
        f"Recall={xgb_test_final['recall']}, F1={xgb_test_final['f1']}, Cost=${xgb_test_final['total_cost_usd']:,.2f}"
    )

    # Save PR curve points from test set
    pr_prec, pr_rec, pr_thr = precision_recall_curve(y_test, test_prob_xgb)
    pr_curve_df = pd.DataFrame(
        {
            "precision": pr_prec[:-1],
            "recall": pr_rec[:-1],
            "threshold": pr_thr,
        }
    )

    # --- SHAP explanations ---
    _log("7) Computing SHAP global summary and sample local explanations...")
    explainer = build_tree_explainer(xgb)
    shap_sample_size = min(2000, len(X_val_xgb))
    shap_sample = X_val_xgb.sample(n=shap_sample_size, random_state=RANDOM_SEED)
    global_shap_df = get_global_shap_importance(explainer, shap_sample, top_k=20)

    # Pick 3 illustrative test transactions (highest risk, borderline near threshold, lowest risk)
    high_idx = int(np.argmax(test_prob_xgb))
    mid_idx = int(np.argmin(np.abs(test_prob_xgb - xgb_best_thr)))
    low_idx = int(np.argmin(test_prob_xgb))

    shap_examples = {}
    for label, pos in [("high_risk", high_idx), ("borderline", mid_idx), ("low_risk", low_idx)]:
        shap_examples[label] = {
            "transaction_id": int(test_df.iloc[pos]["TransactionID"]),
            "predicted_prob": round(float(test_prob_xgb[pos]), 5),
            "predicted_label": int(test_prob_xgb[pos] >= xgb_best_thr),
            "true_label": int(y_test[pos]),
            "top_reasons": explain_transaction_shap(explainer, X_test_xgb.iloc[[pos]], top_k=6),
        }

    # --- Save artifacts for Phases 2 and 3 ---
    xgb.save_model(ARTIFACTS_DIR / "xgb_model.json")
    with open(ARTIFACTS_DIR / "freq_encoder.json", "w", encoding="utf-8") as f:
        json.dump(freq_enc.to_dict(), f)

    metadata = {
        "feature_columns": usable_cols,
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "low_card_categorical_columns": low_card_cat_cols,
        "dropped_columns_count": len(dropped_report),
        "threshold": xgb_best_thr,
        "cost_fn_usd": COST_FN,
        "cost_fp_usd": COST_FP,
        "scale_pos_weight": round(scale_pos_weight, 4),
        "best_iteration": int(xgb.best_iteration),
        "split_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "time_boundaries": {
            "train_min_dt": float(train_df[TIME_COL].min()),
            "train_max_dt": float(train_df[TIME_COL].max()),
            "val_min_dt": float(val_df[TIME_COL].min()),
            "val_max_dt": float(val_df[TIME_COL].max()),
            "test_min_dt": float(test_df[TIME_COL].min()),
            "test_max_dt": float(test_df[TIME_COL].max()),
        },
    }
    with open(ARTIFACTS_DIR / "feature_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    results = {
        "eda": eda_summary,
        "split_fraud_rates_pct": {
            "train": round(float(y_train.mean() * 100), 4),
            "val": round(float(y_val.mean() * 100), 4),
            "test": round(float(y_test.mean() * 100), 4),
        },
        "costs_usd": {"fn": COST_FN, "fp": COST_FP},
        "validation_logreg_thr_0.5": lr_val_default,
        "validation_logreg_cost_opt": lr_val_tuned,
        "validation_xgb_thr_0.5": xgb_val_default,
        "validation_xgb_cost_opt": xgb_val_tuned,
        "test_xgb_final": xgb_test_final,
    }
    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    cost_curve_df.to_csv(ARTIFACTS_DIR / "threshold_curve.csv", index=False)
    pr_curve_df.to_csv(ARTIFACTS_DIR / "pr_curve.csv", index=False)
    global_shap_df.to_csv(ARTIFACTS_DIR / "shap_global.csv", index=False)
    with open(ARTIFACTS_DIR / "shap_examples.json", "w", encoding="utf-8") as f:
        json.dump(shap_examples, f, indent=2)

    print(f"Done. All Phase 1 artifacts saved to {ARTIFACTS_DIR}")
    return results


if __name__ == "__main__":
    run_training()
