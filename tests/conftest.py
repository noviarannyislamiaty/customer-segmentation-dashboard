import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from custseg.data import generate  # noqa: E402
from custseg.pipeline import run  # noqa: E402


@pytest.fixture(scope="session")
def small_data():
    cust, tx = generate(n_customers=900, seed=7)
    tx["order_date"] = pd.to_datetime(tx["order_date"])
    cust["signup_date"] = pd.to_datetime(cust["signup_date"])
    return cust, tx


@pytest.fixture(scope="session")
def small_result(small_data):
    cust, tx = small_data
    return run(cust, tx, ks=range(3, 8), seed=7)
