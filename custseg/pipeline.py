"""End-to-end segmentation pipeline (pure computation, no file output)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import adjusted_rand_score

from .clustering import KSelection, choose_k
from .config import K_RANGE, SEED, SNAPSHOT
from .features import build_features, model_matrix, rfm_scores
from .kpis import add_customer_kpis, churn_auc, cohort_retention, holdout_outcome, segment_kpis
from .labeling import assign_labels, cluster_profiles, order_key, tenure_score


@dataclass
class SegmentationResult:
    """Everything the reporting layer needs."""

    customers: pd.DataFrame      # one row per customer: features, scores, segment, KPIs
    segments: pd.DataFrame       # one row per segment, ordered best -> worst
    selection: KSelection
    cohorts: pd.DataFrame
    label_map: dict[int, str]
    metrics: dict[str, float]


def run(customers: pd.DataFrame, transactions: pd.DataFrame, snapshot: pd.Timestamp = SNAPSHOT,
        ks: range = K_RANGE, seed: int = SEED) -> SegmentationResult:
    """Run features -> clustering -> labels -> KPIs on the given data."""
    feats = build_features(transactions, snapshot)
    X, _ = model_matrix(feats)
    sel = choose_k(X, ks=ks, seed=seed)

    scores = rfm_scores(feats)
    scores["T"] = tenure_score(feats["tenure_days"])
    df = feats.join(scores)
    df["cluster"] = sel.labels
    label_map = assign_labels(cluster_profiles(scores, sel.labels))
    df["segment"] = df["cluster"].map(label_map)
    df = add_customer_kpis(df)
    df["churned_holdout"] = holdout_outcome(transactions, df.index, snapshot)
    if "true_persona" in customers:
        df = df.join(customers.set_index("customer_id")["true_persona"])

    seg = segment_kpis(df, transactions, snapshot)
    seg = seg.loc[sorted(seg.index, key=order_key)]

    metrics = {
        "n_customers": int(len(df)),
        "n_transactions_total": int(len(transactions)),
        "n_transactions_used": int((transactions["order_date"] < snapshot).sum()),
        "chosen_k": int(sel.best_k),
        "elbow_k": int(sel.elbow_k),
        "best_silhouette": float(max(sel.silhouette)),
        "churn_risk_auc_holdout": churn_auc(df["churn_risk"], df["churned_holdout"]),
        "recency_only_auc_holdout": churn_auc(df["recency_days"].astype(float), df["churned_holdout"]),
        "holdout_churn_rate": float(df["churned_holdout"].mean()),
        "total_revenue": float(df["monetary"].sum()),
    }
    if "true_persona" in df:
        metrics["ari_vs_hidden_persona"] = float(adjusted_rand_score(df["true_persona"], df["cluster"]))
    return SegmentationResult(df, seg, sel, cohort_retention(transactions, snapshot), label_map, metrics)
