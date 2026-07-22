"""
test_models.py

Tests for the three modeling approaches -- confirming each produces
sane, valid output rather than testing for a specific accuracy target
(that's what benchmark.py's real, tracked results are for).
"""

import numpy as np
import pandas as pd
import pytest

from src.models import predict_naive_heuristic, fit_bg_nbd_gamma_gamma, get_ml_regression_models, ML_FEATURE_COLUMNS


def test_naive_heuristic_returns_non_negative_predictions(small_rfm):
    predictions = predict_naive_heuristic(small_rfm, holdout_weeks=39)
    assert (predictions >= 0).all()


def test_naive_heuristic_zero_frequency_customers_predict_zero(small_rfm):
    """A customer with frequency=0 (never made a repeat purchase) has an
    undefined 'purchase rate' -- the heuristic should predict 0 for them,
    not NaN or a crash."""
    zero_freq = small_rfm[small_rfm["frequency"] == 0]
    if len(zero_freq) == 0:
        pytest.skip("No zero-frequency customers in this data slice")
    predictions = predict_naive_heuristic(zero_freq, holdout_weeks=39)
    assert (predictions == 0).all()


def test_naive_heuristic_scales_with_holdout_weeks(small_rfm):
    """Predicting over a longer holdout window should never predict LESS
    total spend than a shorter window, for the same customers."""
    short = predict_naive_heuristic(small_rfm, holdout_weeks=10)
    long = predict_naive_heuristic(small_rfm, holdout_weeks=40)
    assert long.sum() >= short.sum()


def test_bg_nbd_gamma_gamma_returns_non_negative_predictions(rfm):
    """Uses the FULL rfm fixture (not small_rfm) because BG/NBD needs a
    reasonably large sample to fit stable population-level parameters."""
    predictions = fit_bg_nbd_gamma_gamma(rfm, holdout_weeks=39)
    assert (predictions >= 0).all()
    assert not predictions.isnull().any()


def test_bg_nbd_gamma_gamma_handles_zero_monetary_value_edge_case(rfm):
    """Regression test for a real bug found while building this project:
    Gamma-Gamma crashes on repeat customers with monetary_value == 0
    (undefined for its Gamma distribution assumption). Confirms the fix
    (excluding them from the FIT, giving them a fallback prediction) still
    produces a valid, non-crashing result end to end."""
    zero_monetary_repeat = rfm[(rfm["frequency"] > 0) & (rfm["monetary_value"] == 0)]
    assert len(zero_monetary_repeat) > 0, "Test fixture should contain this known edge case"

    predictions = fit_bg_nbd_gamma_gamma(rfm, holdout_weeks=39)
    # Should not raise, and the edge-case customers should still get a
    # valid (non-null, non-negative) prediction via the fallback path.
    assert not predictions.loc[zero_monetary_repeat.index].isnull().any()


def test_ml_regression_models_fit_and_predict(small_rfm):
    y = pd.Series(np.random.default_rng(0).exponential(20, len(small_rfm)), index=small_rfm.index)
    X = small_rfm[ML_FEATURE_COLUMNS]

    for name, model in get_ml_regression_models().items():
        model.fit(X, y)
        predictions = model.predict(X)
        assert len(predictions) == len(X)
        assert not np.isnan(predictions).any()


def test_ml_feature_columns_all_present_in_rfm(rfm):
    """Catches the case where someone renames an RFM column without
    updating ML_FEATURE_COLUMNS -- would otherwise fail deep inside
    sklearn with a confusing KeyError."""
    for col in ML_FEATURE_COLUMNS:
        assert col in rfm.columns
