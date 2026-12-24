"""KMeans with k chosen by silhouette score (elbow curve reported alongside)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .config import K_RANGE, SEED


@dataclass
class KSelection:
    """Diagnostics of the k search."""

    ks: list[int]
    silhouette: list[float]
    inertia: list[float]
    best_k: int
    elbow_k: int
    labels: np.ndarray = field(repr=False)
    centers: np.ndarray = field(repr=False)


def elbow_point(ks: list[int], inertia: list[float]) -> int:
    """Return the k farthest from the chord between the first and last inertia points."""
    if len(ks) < 3:
        return int(ks[0])
    x = np.asarray(ks, dtype=float)
    y = np.asarray(inertia, dtype=float)
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min() + 1e-12)
    # distance to the line from (0, yn[0]) to (1, yn[-1])
    a, b = yn[-1] - yn[0], -1.0
    c = yn[0]
    d = np.abs(a * xn + b * yn + c) / np.hypot(a, b)
    return int(x[int(np.argmax(d))])


def choose_k(X: np.ndarray, ks: range = K_RANGE, seed: int = SEED,
             sample_size: int | None = None) -> KSelection:
    """Fit KMeans for every k, score with silhouette and keep the best.

    Args:
        X: scaled feature matrix.
        ks: candidate cluster counts.
        seed: random state for KMeans and silhouette sampling.
        sample_size: optional silhouette subsample for speed (None = all rows).
    """
    sils, inertias, fits = [], [], {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        fits[k] = km
        inertias.append(float(km.inertia_))
        sils.append(float(silhouette_score(X, km.labels_, sample_size=sample_size, random_state=seed)))
    ks_list = list(ks)
    best = ks_list[int(np.argmax(sils))]
    return KSelection(ks_list, sils, inertias, best, elbow_point(ks_list, inertias),
                      fits[best].labels_, fits[best].cluster_centers_)
