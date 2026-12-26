"""Unit tests for Phase 1 core ML logic.

Note: These tiny inline DataFrames verify math, ordering, and anti-leakage
invariants only. They are NEVER used to train or report model results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from src.data import select_usable_columns, time_based_split
from src.explain import build_tree_explainer, describe_feature, explain_transaction_shap
from src.features import FrequencyEncoder, add_past_only_features
from src.train import compute_cost, find_best_threshold_by_cost


def _tiny_tx_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5, 6],
            "TransactionDT": [100, 200, 200, 3800, 90000, 90100],
            "TransactionAmt": [50.25, 100.00, 200.00, 150.00, 300.00, 10.50],
            "card1": [1000, 1000, 1000, 1000, 1000, 9999],
            "addr1": [200, 200, 200, 200, 200, 888],
            "P_emaildomain": ["a.com", "a.com", "a.com", "a.com", "b.com", "c.com"],
            "R_emaildomain": ["a.com", "b.com", "a.com", None, "b.com", "c.com"],
            "id_01": [1.0, None, 2.0, None, None, None],
            "isFraud": [0, 0, 1, 0, 1, 0],
        }
    )


def test_time_based_split_strict_order_and_no_overlap() -> None:
    df = _tiny_tx_df().sample(frac=1.0, random_state=7)  # shuffle input
    train_df, val_df, test_df = time_based_split(df, train_ratio=0.5, val_ratio=0.25)

    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    assert set(train_df["TransactionID"]).isdisjoint(val_df["TransactionID"])
    assert set(train_df["TransactionID"]).isdisjoint(test_df["TransactionID"])
    assert set(val_df["TransactionID"]).isdisjoint(test_df["TransactionID"])
    assert train_df["TransactionDT"].max() <= val_df["TransactionDT"].min()
    assert val_df["TransactionDT"].max() <= test_df["TransactionDT"].min()


def test_time_based_split_keeps_same_timestamp_together() -> None:
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5, 6],
            "TransactionDT": [10, 20, 20, 30, 40, 50],
            "isFraud": [0, 0, 1, 0, 0, 0],
        }
    )
    train_df, val_df, _ = time_based_split(df, train_ratio=0.34, val_ratio=0.33)
    # Both rows with DT=20 must stay in train_df rather than splitting across train/val
    assert (train_df["TransactionDT"] == 20).sum() == 2
    assert (val_df["TransactionDT"] == 20).sum() == 0


def test_past_only_features_have_no_future_leakage() -> None:
    df_a = _tiny_tx_df()
    df_b = df_a.copy()
    # Mutate future amount and label for TransactionID=5
    df_b.loc[df_b["TransactionID"] == 5, "TransactionAmt"] = 999999.0
    df_b.loc[df_b["TransactionID"] == 5, "isFraud"] = 0

    feat_a, _ = add_past_only_features(df_a)
    feat_b, _ = add_past_only_features(df_b)

    earlier_a = feat_a[feat_a["TransactionID"].isin([1, 2, 3, 4])].drop(columns=["isFraud"])
    earlier_b = feat_b[feat_b["TransactionID"].isin([1, 2, 3, 4])].drop(columns=["isFraud"])
    pd.testing.assert_frame_equal(earlier_a, earlier_b)


def test_same_timestamp_rows_do_not_leak_each_other() -> None:
    df = _tiny_tx_df()
    feat, _ = add_past_only_features(df)

    # TransactionID 2 and 3 both happen at DT=200 after TransactionID 1 (DT=100, amt=50.25)
    row2 = feat[feat["TransactionID"] == 2].iloc[0]
    row3 = feat[feat["TransactionID"] == 3].iloc[0]

    assert row2["tx_count_prior"] == 1
    assert row3["tx_count_prior"] == 1
    assert row2["time_since_prev_tx"] == pytest.approx(100.0)
    assert row3["time_since_prev_tx"] == pytest.approx(100.0)


def test_card_proxy_cold_start_and_velocity_math() -> None:
    df = _tiny_tx_df()
    feat, _ = add_past_only_features(df)

    # First tx for 1000_200 -> cold start
    r1 = feat[feat["TransactionID"] == 1].iloc[0]
    assert r1["tx_count_prior"] == 0
    assert r1["tx_count_1h"] == 0
    assert r1["tx_count_24h"] == 0
    assert np.isnan(r1["time_since_prev_tx"])
    assert np.isnan(r1["amt_ratio_to_prev_mean"])
    assert r1["amt_cents"] == pytest.approx(0.25)
    assert r1["email_domain_match"] == 1
    assert r1["has_identity_info"] == 1

    # tx 4 at DT=3800: tx1 (100) is 3700s ago (outside 1h, inside 24h); tx2 & tx3 (200) inside 1h
    r4 = feat[feat["TransactionID"] == 4].iloc[0]
    assert r4["tx_count_prior"] == 3
    assert r4["tx_count_1h"] == 2
    assert r4["tx_count_24h"] == 3
    prev_mean = (50.25 + 100.0 + 200.0) / 3.0
    assert r4["amt_diff_from_prev_mean"] == pytest.approx(150.0 - prev_mean, rel=1e-5)
    assert r4["amt_ratio_to_prev_mean"] == pytest.approx(150.0 / prev_mean, rel=1e-5)


def test_select_usable_columns_drops_constant_and_high_missing() -> None:
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [1, 2, 3, 4],
            "isFraud": [0, 0, 1, 0],
            "good_col": [1.0, 2.0, 3.0, 4.0],
            "const_col": [5.0, 5.0, 5.0, 5.0],
            "mostly_nan": [1.0, np.nan, np.nan, np.nan],
        }
    )
    keep, dropped = select_usable_columns(df, max_missing_ratio=0.5)
    assert keep == ["good_col"]
    assert "const_col" in dropped
    assert "mostly_nan" in dropped


def test_frequency_encoder_unseen_category_is_zero() -> None:
    train = pd.DataFrame({"ProductCD": ["W", "W", "C", None]})
    test = pd.DataFrame({"ProductCD": ["W", "Z", None]})

    enc = FrequencyEncoder().fit(train, ["ProductCD"])
    out = enc.transform(test, ["ProductCD"])

    assert out["ProductCD"].iloc[0] == pytest.approx(0.5)
    assert out["ProductCD"].iloc[1] == pytest.approx(0.0)
    assert np.isnan(out["ProductCD"].iloc[2])


def test_cost_calculation_and_threshold_selection() -> None:
    # tn=80, fp=10, fn=2, tp=8 -> 2*200 + 10*10 = 500
    assert compute_cost(tn=80, fp=10, fn=2, tp=8, cost_fn=200.0, cost_fp=10.0) == 500.0

    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_prob = np.array([0.05, 0.10, 0.20, 0.30, 0.45, 0.90])
    best_thr, best_cost, curve = find_best_threshold_by_cost(
        y_true, y_prob, cost_fn=200.0, cost_fp=10.0, step=0.05
    )
    assert best_cost == 0.0
    assert 0.30 < best_thr <= 0.45
    assert not curve.empty


def test_anonymised_feature_flagging() -> None:
    is_anon_amt, _ = describe_feature("TransactionAmt")
    is_anon_v, note_v = describe_feature("V258")
    is_anon_c, _ = describe_feature("C1")

    assert is_anon_amt is False
    assert is_anon_v is True
    assert "anonymised" in note_v.lower()
    assert is_anon_c is True


def test_explain_transaction_shap_format() -> None:
    X = pd.DataFrame(
        {
            "TransactionAmt": [10, 20, 30, 40, 200, 250, 300, 350],
            "V1": [0, 0, 0, 0, 1, 1, 1, 1],
        }
    )
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    model = XGBClassifier(n_estimators=5, max_depth=2, random_state=42)
    model.fit(X, y)

    explainer = build_tree_explainer(model)
    reasons = explain_transaction_shap(explainer, X.iloc[[5]], top_k=2)

    assert len(reasons) == 2
    for r in reasons:
        assert set(r.keys()) == {
            "feature",
            "value",
            "shap_value",
            "direction",
            "is_anonymised",
            "feature_note",
        }
