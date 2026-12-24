"""Seeded synthetic data generator for a fictional subscription e-commerce brand.

Every customer gets a hidden *persona* (champion, loyal, ...) that drives order
cadence, basket size, discount use and when they stop buying. The persona is
written to ``customers.csv`` as ``true_persona`` purely as a ground truth for
sanity checks; it is never used as a model feature.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_END, DATA_START, SEED, SNAPSHOT

CATEGORIES = ["Coffee & Tea", "Snacks", "Pantry Staples", "Breakfast", "Sauces & Spices", "Gift Boxes"]
REGIONS = ["North", "South", "East", "West", "Central"]
ACQ_CHANNELS = ["Paid Social", "Search", "Referral", "Organic", "Influencer"]


@dataclass(frozen=True)
class Persona:
    """Behavioral parameters of one hidden customer type."""

    name: str
    weight: float
    gap_days: float          # mean days between orders
    aov: float               # mean order value (USD)
    discount_p: float        # probability an order uses a promo code
    subscription_p: float    # probability an order is a subscription renewal
    signup: tuple[str, str]  # signup date window
    churn: str               # churn model key


PERSONAS: tuple[Persona, ...] = (
    Persona("champion", 0.10, 17, 86, 0.08, 0.80, ("2024-01-01", "2024-10-31"), "active_long"),
    Persona("loyal", 0.18, 29, 56, 0.15, 0.65, ("2024-01-01", "2025-02-28"), "active_mid"),
    Persona("promising", 0.15, 48, 36, 0.55, 0.25, ("2024-03-01", "2025-05-31"), "active_short"),
    Persona("new", 0.13, 26, 44, 0.35, 0.50, ("2025-06-15", "2025-09-25"), "active_mid"),
    Persona("at_risk", 0.14, 21, 72, 0.12, 0.70, ("2024-01-01", "2024-08-31"), "lapsed_recent"),
    Persona("hibernating", 0.17, 70, 40, 0.40, 0.20, ("2024-01-01", "2024-12-31"), "lapsed_old"),
    Persona("lost", 0.13, 35, 31, 0.60, 0.10, ("2024-01-01", "2024-12-31"), "one_and_done"),
)


def _churn_date(rng: np.random.Generator, key: str, signup: pd.Timestamp) -> pd.Timestamp:
    """Date after which the customer stops ordering."""
    if key == "active_long":
        return SNAPSHOT - pd.Timedelta(days=30) + pd.Timedelta(days=float(rng.exponential(900)))
    if key == "active_mid":
        return SNAPSHOT - pd.Timedelta(days=30) + pd.Timedelta(days=float(rng.exponential(450)))
    if key == "active_short":
        return SNAPSHOT - pd.Timedelta(days=45) + pd.Timedelta(days=float(rng.exponential(240)))
    if key == "lapsed_recent":
        return SNAPSHOT - pd.Timedelta(days=float(rng.uniform(95, 260)))
    if key == "lapsed_old":
        return SNAPSHOT - pd.Timedelta(days=float(rng.uniform(220, 420)))
    if key == "one_and_done":
        return signup + pd.Timedelta(days=float(rng.uniform(1, 75)))
    raise ValueError(f"unknown churn key {key!r}")


def generate(n_customers: int = 5000, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate ``(customers, transactions)`` DataFrames deterministically.

    Args:
        n_customers: number of customers to simulate.
        seed: RNG seed; identical seeds give identical data.
    """
    rng = np.random.default_rng(seed)
    weights = np.array([p.weight for p in PERSONAS])
    persona_idx = rng.choice(len(PERSONAS), size=n_customers, p=weights / weights.sum())

    customers: list[dict] = []
    orders: list[dict] = []
    order_no = 0
    for i, pidx in enumerate(persona_idx):
        p = PERSONAS[pidx]
        cid = f"C{i + 1:05d}"
        lo, hi = pd.Timestamp(p.signup[0]), pd.Timestamp(p.signup[1])
        signup = lo + pd.Timedelta(days=int(rng.integers(0, (hi - lo).days + 1)))
        stop = min(_churn_date(rng, p.churn, signup), DATA_END)
        cust_gap = p.gap_days * rng.lognormal(0, 0.25)
        cust_aov = p.aov * rng.lognormal(0, 0.30)
        cat_pref = rng.dirichlet(np.ones(len(CATEGORIES)) * 0.8)
        customers.append({
            "customer_id": cid,
            "signup_date": signup.date().isoformat(),
            "region": REGIONS[int(rng.integers(len(REGIONS)))],
            "acquisition_channel": ACQ_CHANNELS[int(rng.integers(len(ACQ_CHANNELS)))],
            "true_persona": p.name,
        })
        t = signup + pd.Timedelta(days=float(rng.uniform(0, 3)))
        max_orders = 3 if p.churn == "one_and_done" else 10_000
        n = 0
        while t <= stop and t <= DATA_END and n < max_orders:
            items = int(rng.integers(1, 7))
            discount = bool(rng.random() < p.discount_p)
            value = cust_aov * rng.lognormal(0, 0.22) * (0.85 if discount else 1.0)
            order_no += 1
            orders.append({
                "order_id": f"O{order_no:07d}",
                "customer_id": cid,
                "order_date": t.normalize().date().isoformat(),
                "order_value": round(float(value), 2),
                "items": items,
                "discount_used": discount,
                "is_subscription": bool(rng.random() < p.subscription_p),
                "channel": "app" if rng.random() < 0.45 else "web",
                "category": CATEGORIES[int(rng.choice(len(CATEGORIES), p=cat_pref))],
            })
            n += 1
            t = t + pd.Timedelta(days=max(1.0, float(rng.gamma(4.0, cust_gap / 4.0))))
    cust_df = pd.DataFrame(customers)
    tx_df = pd.DataFrame(orders)
    # Customers who never ordered (signup after stop) are dropped for consistency.
    cust_df = cust_df[cust_df["customer_id"].isin(tx_df["customer_id"])].reset_index(drop=True)
    return cust_df, tx_df


def write(data_dir: Path, n_customers: int = 5000, seed: int = SEED) -> tuple[Path, Path]:
    """Generate data and write ``customers.csv`` and ``transactions.csv``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cust, tx = generate(n_customers, seed)
    cp, tp = data_dir / "customers.csv", data_dir / "transactions.csv"
    cust.to_csv(cp, index=False)
    tx.to_csv(tp, index=False)
    return cp, tp


def load(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load customers and transactions with parsed dates."""
    cust = pd.read_csv(data_dir / "customers.csv", parse_dates=["signup_date"])
    tx = pd.read_csv(data_dir / "transactions.csv", parse_dates=["order_date"])
    return cust, tx
