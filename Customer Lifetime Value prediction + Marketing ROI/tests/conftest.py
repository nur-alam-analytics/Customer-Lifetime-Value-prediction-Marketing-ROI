"""
conftest.py

Shared fixtures so every test file gets consistent setup without
reloading/reprocessing the full dataset independently.
"""

import pytest

from src.data_loader import load_raw_transactions
from src.rfm_features import split_calibration_holdout, compute_rfm_features, compute_holdout_target


@pytest.fixture(scope="session")
def transactions():
    return load_raw_transactions("data/raw/CDNOW_master.txt")


@pytest.fixture(scope="session")
def split(transactions):
    return split_calibration_holdout(transactions, "1997-09-30", "1998-06-30")


@pytest.fixture(scope="session")
def rfm(split):
    return compute_rfm_features(split.calibration_transactions, split.cutoff_date)


@pytest.fixture(scope="session")
def holdout_target(split, rfm):
    return compute_holdout_target(split.holdout_transactions, rfm.index)


@pytest.fixture(scope="session")
def holdout_weeks(split):
    return (split.holdout_end_date - split.cutoff_date).days / 7


@pytest.fixture(scope="session")
def small_rfm(rfm):
    """A small slice for fast tests that don't need the full 23,570 customers."""
    return rfm.iloc[:300]
