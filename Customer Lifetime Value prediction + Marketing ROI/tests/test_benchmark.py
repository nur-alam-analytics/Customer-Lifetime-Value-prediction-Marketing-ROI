"""
test_benchmark.py

WHY THESE TESTS MATTER MORE THAN THEY LOOK
--------------------------------------------
While building this project, compute_gain_capture()'s bootstrap CI produced
mathematically impossible bounds (>100% of revenue captured) due to a
subtle pandas .loc[] duplicate-label expansion bug. That bug is fixed, but
a fix without a regression test is a fix that can silently come back the
next time someone "simplifies" this code. test_gain_capture_ci_bounds_are_
valid_probability exists specifically to make that impossible.
"""

import numpy as np
import pandas as pd
import pytest

from src.benchmark import (
    compute_gain_capture, bootstrap_gain_capture_ci, compare_gain_capture, build_leaderboard,
)
from src.benchmark import ModelBenchmarkResult


def test_gain_capture_perfect_model_captures_everything():
    """A model that ranks customers in EXACTLY the right order should
    capture 100% of revenue in the top X% if all revenue is concentrated
    there -- a known-answer sanity check."""
    actuals = pd.Series([100, 0, 0, 0, 0])
    predictions = pd.Series([100, 0, 0, 0, 0])  # perfectly identifies the one big spender
    capture = compute_gain_capture(predictions, actuals, top_pct=0.2)
    assert capture == pytest.approx(1.0)


def test_gain_capture_random_model_captures_roughly_top_pct():
    """A model with NO predictive skill (predictions uncorrelated with
    actuals) should capture roughly top_pct of revenue on average -- not
    exactly, since this is a single random draw, but in the right
    ballpark for a large enough sample."""
    rng = np.random.default_rng(42)
    actuals = pd.Series(rng.exponential(scale=50, size=5000))
    predictions = pd.Series(rng.permutation(actuals.values))  # same values, random order -- zero skill
    capture = compute_gain_capture(predictions, actuals, top_pct=0.2)
    assert 0.15 < capture < 0.25  # should be close to 0.2, not exactly


def test_gain_capture_is_never_negative_or_above_one():
    """A basic sanity bound: gain-capture is a FRACTION OF TOTAL REVENUE
    captured by a subset of customers -- it can never be negative, and it
    can never exceed 1.0 (100% of all revenue)."""
    rng = np.random.default_rng(1)
    actuals = pd.Series(rng.exponential(scale=30, size=500))
    predictions = pd.Series(rng.exponential(scale=30, size=500))
    for top_pct in [0.05, 0.1, 0.2, 0.5, 0.9]:
        capture = compute_gain_capture(predictions, actuals, top_pct)
        assert 0.0 <= capture <= 1.0


def test_gain_capture_ci_bounds_are_valid_probability():
    """REGRESSION TEST for a real bug found while building this project:
    the bootstrap CI once produced bounds like [1.24, 1.56] -- mathematically
    impossible for a metric that must lie in [0, 1]. Caused by pandas
    .loc[] doing a cartesian-product expansion on duplicate index labels
    created by bootstrap resampling with replacement. Fixed by switching
    to positional numpy indexing throughout. This test exists so that fix
    can never silently regress.
    """
    rng = np.random.default_rng(7)
    actuals = pd.Series(rng.exponential(scale=40, size=1000))
    predictions = pd.Series(rng.exponential(scale=40, size=1000))

    point, ci_low, ci_high = bootstrap_gain_capture_ci(predictions, actuals, top_pct=0.2, n_bootstrap=200)

    assert 0.0 <= ci_low <= 1.0, f"ci_low={ci_low} is not a valid probability"
    assert 0.0 <= ci_high <= 1.0, f"ci_high={ci_high} is not a valid probability"
    assert ci_low <= point <= ci_high, "point estimate should fall within its own CI"


def test_gain_capture_ci_widens_with_smaller_sample():
    """A basic statistical sanity check: a smaller sample should produce
    a WIDER confidence interval than a larger one, all else equal --
    catches a CI computation that's silently ignoring sample size."""
    rng = np.random.default_rng(3)
    large_actuals = pd.Series(rng.exponential(scale=30, size=2000))
    large_predictions = pd.Series(rng.exponential(scale=30, size=2000))
    small_actuals = large_actuals.iloc[:100]
    small_predictions = large_predictions.iloc[:100]

    _, low_large, high_large = bootstrap_gain_capture_ci(large_predictions, large_actuals, 0.2, n_bootstrap=300)
    _, low_small, high_small = bootstrap_gain_capture_ci(small_predictions, small_actuals, 0.2, n_bootstrap=300)

    assert (high_small - low_small) > (high_large - low_large)


def test_compare_gain_capture_detects_obvious_difference():
    """Model A perfectly identifies the top spenders; Model B is random.
    The paired bootstrap interval should exclude zero for this clear separation."""
    rng = np.random.default_rng(11)
    actuals = pd.Series(rng.exponential(scale=50, size=2000))
    predictions_a = actuals.copy()  # perfect ranking
    predictions_b = pd.Series(rng.permutation(actuals.values))  # random ranking

    result = compare_gain_capture(predictions_a, predictions_b, actuals, top_pct=0.2, n_bootstrap=300)
    assert result["diff"] > 0
    assert result["ci_excludes_zero"] is True


def test_compare_gain_capture_no_difference_for_identical_predictions():
    """Comparing a model against an exact copy of itself must show zero
    difference and an interval containing zero -- the most basic sanity check for the
    comparison logic."""
    rng = np.random.default_rng(5)
    actuals = pd.Series(rng.exponential(scale=30, size=500))
    predictions = pd.Series(rng.exponential(scale=30, size=500))

    result = compare_gain_capture(predictions, predictions, actuals, top_pct=0.2, n_bootstrap=200)
    assert result["diff"] == pytest.approx(0.0)
    assert result["ci_excludes_zero"] is False


def test_build_leaderboard_sorts_by_capture_descending():
    results = {
        "Low": ModelBenchmarkResult(
            model_name="Low", predictions=pd.Series([1]), actuals=pd.Series([1]),
            mae=1.0, rmse=1.0, spearman_corr=0.1,
            gain_capture_pct={0.2: {"estimate": 0.25, "ci_low": 0.2, "ci_high": 0.3}},
        ),
        "High": ModelBenchmarkResult(
            model_name="High", predictions=pd.Series([1]), actuals=pd.Series([1]),
            mae=1.0, rmse=1.0, spearman_corr=0.5,
            gain_capture_pct={0.2: {"estimate": 0.60, "ci_low": 0.55, "ci_high": 0.65}},
        ),
    }
    leaderboard = build_leaderboard(results, top_pct=0.2)
    assert leaderboard.iloc[0]["model"] == "High"
