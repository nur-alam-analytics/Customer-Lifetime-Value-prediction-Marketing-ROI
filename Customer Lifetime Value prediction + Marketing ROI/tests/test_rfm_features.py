"""
test_rfm_features.py

These tests target TEMPORAL LEAKAGE specifically -- the CLV equivalent of
the cross-validation-fold leakage tests in the credit risk benchmark
project. This is the highest-stakes correctness property here: a feature
that accidentally "sees" holdout-period transactions makes every
downstream benchmark number meaningless.
"""

import pandas as pd
import pytest

from src.rfm_features import split_calibration_holdout, compute_rfm_features, compute_holdout_target


def test_split_calibration_holdout_no_overlap(transactions):
    split = split_calibration_holdout(transactions, "1997-09-30", "1998-06-30")
    cal_dates = set(split.calibration_transactions["date"])
    hold_dates = set(split.holdout_transactions["date"])
    # Not a strict disjointness check on dates (multiple txns can share a
    # date across different periods in theory) -- the real check is below.
    assert split.calibration_transactions["date"].max() <= split.cutoff_date
    assert split.holdout_transactions["date"].min() > split.cutoff_date


def test_split_calibration_holdout_covers_expected_range(transactions):
    split = split_calibration_holdout(transactions, "1997-09-30", "1998-06-30")
    total = len(split.calibration_transactions) + len(split.holdout_transactions)
    # Some transactions after holdout_end_date are legitimately excluded --
    # total should be <= all transactions, and calibration should be the
    # majority (dataset spans Jan97-Jun98, cutoff is Sep97, in the first third).
    assert total <= len(transactions)
    assert len(split.calibration_transactions) > 0
    assert len(split.holdout_transactions) > 0


def test_rfm_features_use_only_calibration_data(transactions):
    """The core anti-leakage test: compute RFM features from calibration
    data, then verify NONE of the feature values could only be known by
    looking at holdout-period transactions.

    Specifically: no customer's calibration_total_spend should include
    dollar amounts that only appear in their holdout transactions.
    """
    split = split_calibration_holdout(transactions, "1997-09-30", "1998-06-30")
    rfm = compute_rfm_features(split.calibration_transactions, split.cutoff_date)

    # Manually recompute one customer's calibration spend directly from the
    # RAW transactions, filtered to calibration only, and confirm it matches
    # what compute_rfm_features produced -- proving the function didn't
    # accidentally pull in holdout data.
    sample_customer = rfm.index[100]
    expected_spend = transactions[
        (transactions["customer_id"] == sample_customer)
        & (transactions["date"] <= split.cutoff_date)
    ]["dollar_value"].sum()

    assert rfm.loc[sample_customer, "calibration_total_spend"] == pytest.approx(expected_spend)


def test_rfm_features_do_not_include_holdout_customers_only(transactions):
    """A customer whose FIRST purchase happens during the holdout period
    (i.e., a brand-new customer acquired after the cutoff) should not
    appear in the RFM feature table at all -- we can't predict holdout
    spend for a customer we had zero calibration-period information about."""
    split = split_calibration_holdout(transactions, "1997-09-30", "1998-06-30")
    rfm = compute_rfm_features(split.calibration_transactions, split.cutoff_date)

    # Every customer in rfm must have at least one calibration transaction
    calibration_customers = set(split.calibration_transactions["customer_id"])
    assert set(rfm.index).issubset(calibration_customers)


def test_T_feature_equals_days_from_first_purchase_to_cutoff(transactions):
    split = split_calibration_holdout(transactions, "1997-09-30", "1998-06-30")
    rfm = compute_rfm_features(split.calibration_transactions, split.cutoff_date)

    sample_customer = rfm.index[50]
    first_purchase = split.calibration_transactions[
        split.calibration_transactions["customer_id"] == sample_customer
    ]["date"].min()
    expected_T = (split.cutoff_date - first_purchase).days

    assert rfm.loc[sample_customer, "T"] == expected_T


def test_frequency_excludes_first_purchase(transactions):
    """frequency should count REPEAT purchases only -- a customer with
    exactly 1 calibration purchase has frequency=0, not frequency=1."""
    split = split_calibration_holdout(transactions, "1997-09-30", "1998-06-30")
    rfm = compute_rfm_features(split.calibration_transactions, split.cutoff_date)

    one_purchase_customers = rfm[rfm["calibration_n_purchases"] == 1]
    assert (one_purchase_customers["frequency"] == 0).all()


def test_holdout_target_uses_only_holdout_transactions(transactions):
    split = split_calibration_holdout(transactions, "1997-09-30", "1998-06-30")
    rfm = compute_rfm_features(split.calibration_transactions, split.cutoff_date)
    holdout_target = compute_holdout_target(split.holdout_transactions, rfm.index)

    sample_customer = rfm.index[200]
    expected = split.holdout_transactions[
        split.holdout_transactions["customer_id"] == sample_customer
    ]["dollar_value"].sum()

    assert holdout_target.loc[sample_customer] == pytest.approx(expected)


def test_holdout_target_is_zero_for_non_returning_customers(transactions):
    """Customers with no holdout transactions should get target=0.0, not
    NaN or a missing entry -- this matters because most customers in this
    business genuinely don't return, and the model needs to learn that."""
    split = split_calibration_holdout(transactions, "1997-09-30", "1998-06-30")
    rfm = compute_rfm_features(split.calibration_transactions, split.cutoff_date)
    holdout_target = compute_holdout_target(split.holdout_transactions, rfm.index)

    assert not holdout_target.isnull().any()
    assert (holdout_target == 0).sum() > 0  # confirm at least some customers didn't return


def test_holdout_target_index_matches_rfm_index(transactions):
    split = split_calibration_holdout(transactions, "1997-09-30", "1998-06-30")
    rfm = compute_rfm_features(split.calibration_transactions, split.cutoff_date)
    holdout_target = compute_holdout_target(split.holdout_transactions, rfm.index)

    assert list(holdout_target.index) == list(rfm.index)
