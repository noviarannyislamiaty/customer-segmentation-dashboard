"""Turn anonymous KMeans clusters into business segment names.

Each cluster is summarized by its mean R/F/M/T quintile scores (T = tenure).
Those profiles are matched one-to-one to named prototypes with the Hungarian
algorithm, so two clusters never get the same label.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# Prototype profiles on the 1-5 quintile scale: (R, F, M, T).
PROTOTYPES: dict[str, tuple[float, float, float, float]] = {
    "Champions": (4.5, 4.5, 4.6, 3.5),
    "Loyal Customers": (3.8, 3.9, 3.7, 3.8),
    "Potential Loyalists": (3.8, 2.8, 2.6, 2.8),
    "New Customers": (4.4, 1.6, 1.7, 1.2),
    "Need Attention": (3.0, 3.0, 3.0, 3.0),
    "At Risk": (2.0, 4.0, 4.0, 4.0),
    "Hibernating": (1.6, 1.8, 1.8, 3.5),
    "Lost": (1.2, 1.2, 1.2, 3.5),
}

# Display order (best -> worst) used by every chart and table.
SEGMENT_ORDER = list(PROTOTYPES)


def tenure_score(tenure_days: pd.Series) -> pd.Series:
    """1-5 quintile score of tenure (5 = longest-standing customers)."""
    ranks = tenure_days.rank(method="first")
    return pd.qcut(ranks, 5, labels=[1, 2, 3, 4, 5]).astype(int)


def cluster_profiles(scores: pd.DataFrame, clusters: np.ndarray) -> pd.DataFrame:
    """Mean R, F, M, T score of each cluster (index = cluster id)."""
    return scores[["R", "F", "M", "T"]].groupby(np.asarray(clusters)).mean()


def assign_labels(profiles: pd.DataFrame) -> dict[int, str]:
    """Map cluster id -> business label using a minimum-distance assignment.

    If there are more clusters than prototypes, extra clusters get the nearest
    prototype name with a numeric suffix.
    """
    names = list(PROTOTYPES)
    proto = np.array([PROTOTYPES[n] for n in names])
    prof = profiles[["R", "F", "M", "T"]].to_numpy(dtype=float)
    cost = np.linalg.norm(prof[:, None, :] - proto[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    mapping = {int(profiles.index[r]): names[c] for r, c in zip(rows, cols)}
    for r, cid in enumerate(profiles.index):
        if int(cid) not in mapping:
            base = names[int(np.argmin(cost[r]))]
            mapping[int(cid)] = f"{base} {r + 1}"
    return mapping


def order_key(label: str) -> int:
    """Sort key placing segments from most to least valuable."""
    for i, name in enumerate(SEGMENT_ORDER):
        if label.startswith(name):
            return i
    return len(SEGMENT_ORDER)
