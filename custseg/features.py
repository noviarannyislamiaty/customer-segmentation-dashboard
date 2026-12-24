"""RFM and behavioral feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Features fed to KMeans (after the transforms in ``model_matrix``).
# ``overdue_ratio`` = recency / the customer's own typical gap between orders,
# i.e. "how many usual cycles late" a customer is. It separates lapsing
# high-frequency buyers (At Risk) from naturally slow buyers far better than raw
# recency. Chosen after comparing feature sets by silhouette (see README).
CLUSTER_FEATURES = [
    "overdue_ratio", "orders_per_month", "monetary", "tenure_days", "discount_rate",
]
DEFAULT_GAP_DAYS = 60.0  # assumed cycle for single-order customers
_LOG_FEATURES = {"recency_days", "frequency", "monetary", "avg_order_value", "tenure_days", "orders_per_month", "overdue_ratio"}


def build_features(transactions: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    """Compute one row of RFM + behavioral features per customer.

    Only orders strictly before ``snapshot`` are used, so the result never
    leaks information from the holdout window.
    """
    tx = transactions[transactions["order_date"] < snapshot].copy()
    if tx.empty:
        raise ValueError("no transactions before snapshot")
    g = tx.groupby("customer_id")
    first = g["order_date"].min()
    last = g["order_date"].max()
    feats = pd.DataFrame({
        "recency_days": (snapshot - last).dt.days,
        "frequency": g.size(),
        "monetary": g["order_value"].sum().round(2),
        "avg_order_value": g["order_value"].mean().round(2),
        "tenure_days": (snapshot - first).dt.days,
        "discount_rate": g["discount_used"].mean(),
        "subscription_share": g["is_subscription"].mean(),
        "category_diversity": g["category"].nunique(),
        "app_share": g["channel"].apply(lambda s: float((s == "app").mean())),
        "avg_items": g["items"].mean(),
        "first_order": first,
        "last_order": last,
    })
    span = (last - first).dt.days
    feats["avg_gap_days"] = np.where(feats["frequency"] > 1, span / (feats["frequency"] - 1).clip(lower=1), np.nan)
    months = (feats["tenure_days"] / 30.44).clip(lower=1.0)
    feats["orders_per_month"] = feats["frequency"] / months
    gap = feats["avg_gap_days"].fillna(DEFAULT_GAP_DAYS).clip(lower=7.0)
    feats["overdue_ratio"] = feats["recency_days"] / gap
    return feats.sort_index()


def rfm_scores(feats: pd.DataFrame) -> pd.DataFrame:
    """Classic 1-5 quintile R, F and M scores (5 = best)."""
    def q(s: pd.Series, reverse: bool = False) -> pd.Series:
        ranks = s.rank(method="first", ascending=not reverse)
        return pd.qcut(ranks, 5, labels=[1, 2, 3, 4, 5]).astype(int)

    return pd.DataFrame({
        "R": q(feats["recency_days"], reverse=True),
        "F": q(feats["frequency"]),
        "M": q(feats["monetary"]),
    }, index=feats.index)


def model_matrix(feats: pd.DataFrame, columns: list[str] | None = None) -> tuple[np.ndarray, StandardScaler]:
    """Log-transform skewed features and standardize them.

    Args:
        feats: output of :func:`build_features`.
        columns: features to use (defaults to ``CLUSTER_FEATURES``).

    Returns the scaled matrix and the fitted scaler.
    """
    X = feats[columns or CLUSTER_FEATURES].astype(float).copy()
    for col in _LOG_FEATURES & set(X.columns):
        X[col] = np.log1p(X[col])
    scaler = StandardScaler()
    return scaler.fit_transform(X.values), scaler
