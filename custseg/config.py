"""Shared constants: dates, palette and economic assumptions."""

from __future__ import annotations

import pandas as pd

SEED = 42
DATA_START = pd.Timestamp("2024-01-01")
DATA_END = pd.Timestamp("2025-12-31")
# Features are computed on orders before SNAPSHOT; Oct-Dec 2025 is a holdout
# window used to check the churn-risk score against real (synthetic) behavior.
SNAPSHOT = pd.Timestamp("2025-10-01")
HOLDOUT_DAYS = 92

GROSS_MARGIN = 0.38        # share of revenue kept as gross profit
ANNUAL_DISCOUNT = 0.10     # discount rate for CLV
K_RANGE = range(3, 9)      # candidate k values (3..8 -> labels stay actionable)

# Categorical slots (validated default palette, fixed order).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_BLUES = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
             "#2370cd", "#1757ac", "#0e3d7e"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
