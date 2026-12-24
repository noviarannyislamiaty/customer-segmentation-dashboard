import numpy as np
import pandas as pd

from custseg.config import DATA_END, SNAPSHOT
from custseg.data import generate
from custseg.features import build_features, model_matrix, rfm_scores


def test_generator_is_deterministic_and_seed_sensitive():
    c1, t1 = generate(150, seed=3)
    c2, t2 = generate(150, seed=3)
    _, t3 = generate(150, seed=4)
    pd.testing.assert_frame_equal(t1, t2)
    pd.testing.assert_frame_equal(c1, c2)
    assert not t1["order_value"].equals(t3["order_value"])


def test_default_size_meets_brief():
    cust, tx = generate()
    assert 4500 <= len(cust) <= 5000
    assert len(tx) >= 50_000
    assert tx["order_id"].is_unique


def test_transactions_are_consistent(small_data):
    cust, tx = small_data
    assert (tx["order_value"] > 0).all()
    assert tx["order_date"].max() <= DATA_END
    first = tx.groupby("customer_id")["order_date"].min()
    signup = cust.set_index("customer_id")["signup_date"].reindex(first.index)
    assert (first >= signup).all()
    assert set(tx["customer_id"]) == set(cust["customer_id"])


def test_features_ignore_orders_after_snapshot():
    tx = pd.DataFrame({
        "customer_id": ["A", "A", "A", "B"],
        "order_date": pd.to_datetime(["2025-01-01", "2025-03-01", "2025-12-01", "2025-09-21"]),
        "order_value": [10.0, 30.0, 999.0, 50.0],
        "items": [1, 2, 3, 1],
        "discount_used": [True, False, False, False],
        "is_subscription": [False, True, True, True],
        "channel": ["web", "app", "app", "web"],
        "category": ["Snacks", "Snacks", "Coffee & Tea", "Snacks"],
    })
    f = build_features(tx, pd.Timestamp("2025-10-01"))
    a, b = f.loc["A"], f.loc["B"]
    assert a["frequency"] == 2 and a["monetary"] == 40.0
    assert a["recency_days"] == (pd.Timestamp("2025-10-01") - pd.Timestamp("2025-03-01")).days
    assert a["avg_gap_days"] == 59 and a["discount_rate"] == 0.5
    assert np.isclose(a["overdue_ratio"], a["recency_days"] / 59)
    # single-order customer falls back to the default 60-day cycle
    assert np.isclose(b["overdue_ratio"], 10 / 60)


def test_rfm_scores_and_scaling(small_data):
    _, tx = small_data
    f = build_features(tx, SNAPSHOT)
    s = rfm_scores(f)
    assert s.min().min() == 1 and s.max().max() == 5
    # recent buyers get high R, big spenders get high M
    assert s.loc[f["recency_days"].idxmin(), "R"] == 5
    assert s.loc[f["monetary"].idxmax(), "M"] == 5
    X, _ = model_matrix(f)
    assert np.allclose(X.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(X.std(axis=0), 1, atol=1e-6)
