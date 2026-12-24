import numpy as np
import pandas as pd

from custseg.actions import action_for
from custseg.clustering import choose_k, elbow_point
from custseg.config import SNAPSHOT
from custseg.kpis import churn_risk, clv_estimate, cohort_retention, shrunk_order_rate
from custseg.labeling import assign_labels


def test_choose_k_recovers_three_blobs():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [8, 0], [0, 8]])
    X = np.vstack([c + rng.normal(0, 0.6, size=(120, 2)) for c in centers])
    sel = choose_k(X, ks=range(2, 7), seed=0)
    assert sel.best_k == 3
    assert len(sel.silhouette) == len(sel.inertia) == 5
    assert all(a >= b for a, b in zip(sel.inertia, sel.inertia[1:]))


def test_elbow_point_finds_the_knee():
    ks = [1, 2, 3, 4, 5, 6, 7]
    inertia = [1000, 400, 150, 130, 115, 105, 98]
    assert elbow_point(ks, inertia) == 3


def test_labels_are_unique_and_sensible():
    prof = pd.DataFrame({
        "R": [4.6, 1.9, 4.5, 1.1],
        "F": [4.6, 4.1, 1.5, 1.2],
        "M": [4.7, 4.0, 1.6, 1.1],
        "T": [3.6, 4.1, 1.1, 3.4],
    }, index=[10, 11, 12, 13])
    labels = assign_labels(prof)
    assert labels == {10: "Champions", 11: "At Risk", 12: "New Customers", 13: "Lost"}
    assert len(set(labels.values())) == 4


def test_churn_risk_and_clv_behave():
    r = churn_risk(np.array([0.0, 1.0, 2.0, 4.0, 10.0]))
    assert np.all(np.diff(r) > 0) and r[2] == 0.5 and 0 < r.min() and r.max() < 1
    clv = clv_estimate(np.array([1.0, 1.0]), np.array([50.0, 50.0]), np.array([0.1, 0.9]))
    assert clv[0] > clv[1] > 0
    # shrinkage pulls a 1-month-tenure super-buyer toward the median
    rate = shrunk_order_rate(pd.Series([5.0, 1.0, 1.0]), pd.Series([30.0, 600.0, 600.0]))
    assert 1.0 < rate.iloc[0] < 2.0


def test_cohort_retention_shape(small_data):
    _, tx = small_data
    ret = cohort_retention(tx, SNAPSHOT)
    vals = ret.drop(columns="cohort_size")
    assert np.allclose(vals[0], 1.0)
    assert ((vals.fillna(0) >= 0) & (vals.fillna(0) <= 1)).all().all()
    # the latest cohort cannot have month-1 data yet
    assert np.isnan(vals.iloc[-1, 1])


def test_action_plan_lookup_handles_suffixes():
    assert action_for("At Risk")["priority"] == "P1"
    assert action_for("Lost 7")["objective"] == action_for("Lost")["objective"]
