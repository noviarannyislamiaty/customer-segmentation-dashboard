"""Customer- and segment-level KPIs: churn risk, CLV, revenue share, cohorts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import ANNUAL_DISCOUNT, GROSS_MARGIN, HOLDOUT_DAYS


def churn_risk(overdue_ratio: pd.Series | np.ndarray) -> np.ndarray:
    """Heuristic churn-risk score in [0, 1].

    A logistic curve over "cycles overdue": on schedule (ratio ~1) gives ~0.18,
    two cycles late gives 0.5, four cycles late ~0.95. Transparent on purpose;
    it is validated against the holdout window instead of being trained.
    """
    r = np.asarray(overdue_ratio, dtype=float)
    return 1.0 / (1.0 + np.exp(-1.5 * (r - 2.0)))


def clv_estimate(orders_per_month: pd.Series, aov: pd.Series, risk: np.ndarray,
                 margin: float = GROSS_MARGIN, discount: float = ANNUAL_DISCOUNT) -> np.ndarray:
    """Simple margin-based CLV: annual margin x r / (1 + d - r).

    ``r`` (retention proxy) is ``1 - churn_risk`` clipped to [0.05, 0.95], so
    the implied lifetime is bounded.
    """
    annual_margin = np.asarray(orders_per_month) * 12.0 * np.asarray(aov) * margin
    r = np.clip(1.0 - np.asarray(risk), 0.05, 0.95)
    return annual_margin * r / (1.0 + discount - r)


def shrunk_order_rate(orders_per_month: pd.Series, tenure_days: pd.Series, prior_months: float = 6.0) -> pd.Series:
    """Credibility-weighted order rate.

    Short-tenure customers have noisy rates (2 orders in 6 weeks looks like a
    super-buyer), so their rate is blended with the population median using
    weight ``tenure_months / (tenure_months + prior_months)``.
    """
    months = tenure_days / 30.44
    w = months / (months + prior_months)
    return w * orders_per_month + (1 - w) * float(orders_per_month.median())


def add_customer_kpis(feats: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``feats`` with ``churn_risk``, ``clv_order_rate`` and ``clv`` columns."""
    out = feats.copy()
    out["churn_risk"] = churn_risk(out["overdue_ratio"])
    out["clv_order_rate"] = shrunk_order_rate(out["orders_per_month"], out["tenure_days"])
    out["clv"] = clv_estimate(out["clv_order_rate"], out["avg_order_value"], out["churn_risk"])
    return out


def holdout_outcome(transactions: pd.DataFrame, customers: pd.Index, snapshot: pd.Timestamp,
                    days: int = HOLDOUT_DAYS) -> pd.Series:
    """1 if a customer placed NO order in ``[snapshot, snapshot + days)``, else 0."""
    end = snapshot + pd.Timedelta(days=days)
    win = transactions[(transactions["order_date"] >= snapshot) & (transactions["order_date"] < end)]
    active = set(win["customer_id"])
    return pd.Series([0 if c in active else 1 for c in customers], index=customers, name="churned_holdout")


def churn_auc(risk: pd.Series, churned: pd.Series) -> float:
    """ROC AUC of a risk score against observed holdout churn."""
    return float(roc_auc_score(churned.loc[risk.index], risk))


def segment_kpis(cust: pd.DataFrame, transactions: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    """Aggregate KPIs per segment.

    ``cust`` needs columns: segment, recency_days, frequency, monetary,
    avg_order_value, churn_risk, clv and optionally churned_holdout.
    """
    recent = transactions[(transactions["order_date"] < snapshot)
                          & (transactions["order_date"] >= snapshot - pd.Timedelta(days=90))]
    rev90 = recent.groupby("customer_id")["order_value"].sum()
    c = cust.copy()
    c["revenue_90d"] = rev90.reindex(c.index).fillna(0.0)
    g = c.groupby("segment")
    out = pd.DataFrame({
        "customers": g.size(),
        "revenue": g["monetary"].sum(),
        "revenue_90d": g["revenue_90d"].sum(),
        "avg_recency_days": g["recency_days"].mean(),
        "avg_orders": g["frequency"].mean(),
        "avg_order_value": g["avg_order_value"].mean(),
        "avg_clv": g["clv"].mean(),
        "total_clv": g["clv"].sum(),
        "avg_churn_risk": g["churn_risk"].mean(),
        "high_risk_share": g["churn_risk"].apply(lambda s: float((s >= 0.5).mean())),
    })
    out["customer_share"] = out["customers"] / out["customers"].sum()
    out["revenue_share"] = out["revenue"] / out["revenue"].sum()
    out["revenue_90d_share"] = out["revenue_90d"] / out["revenue_90d"].sum()
    if "churned_holdout" in c:
        out["observed_holdout_churn"] = g["churned_holdout"].mean()
    return out


def cohort_retention(transactions: pd.DataFrame, snapshot: pd.Timestamp, max_period: int = 18) -> pd.DataFrame:
    """Monthly cohort retention matrix (rows = first-order month, cols = months since).

    Values are the share of the cohort with >= 1 order in that month. Cells in
    the future relative to ``snapshot`` are NaN.
    """
    tx = transactions[transactions["order_date"] < snapshot].copy()
    tx["order_month"] = tx["order_date"].dt.to_period("M")
    tx["cohort"] = tx.groupby("customer_id")["order_month"].transform("min")
    tx["period"] = (tx["order_month"] - tx["cohort"]).apply(lambda d: d.n)
    counts = tx.groupby(["cohort", "period"])["customer_id"].nunique().unstack(fill_value=0)
    sizes = counts[0]
    ret = counts.div(sizes, axis=0)
    last = (snapshot - pd.Timedelta(days=1)).to_period("M")
    for cohort in ret.index:
        horizon = (last - cohort).n
        ret.loc[cohort, ret.columns > horizon] = np.nan
    ret = ret.loc[:, [c for c in ret.columns if c <= max_period]]
    ret.index = ret.index.astype(str)
    ret.insert(0, "cohort_size", sizes.values)
    return ret
