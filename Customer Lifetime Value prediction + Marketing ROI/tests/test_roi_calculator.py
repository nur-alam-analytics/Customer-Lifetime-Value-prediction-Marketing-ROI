"""
test_roi_calculator.py

Tests for the business-value translation layer -- pure arithmetic on top
of benchmark.py's output, so these tests focus on the arithmetic being
correct and the edge cases being handled sensibly.
"""

import pandas as pd
import pytest

from src.benchmark import _build_result
from src.roi_calculator import estimate_roi, build_roi_summary_table


def _make_result(name, predictions, actuals):
    return _build_result(name, pd.Series(predictions), pd.Series(actuals))


def test_estimate_roi_zero_lift_for_random_quality_model():
    """A model with genuinely no ranking skill (predictions independent of
    actuals) should show close to zero lift over random targeting -- and
    therefore close to zero estimated dollar value."""
    import numpy as np
    rng = np.random.default_rng(0)
    actuals = rng.exponential(30, 2000)
    predictions = rng.permutation(actuals)  # same distribution, random order -- zero skill

    result = _make_result("RandomSkill", predictions, actuals)
    roi = estimate_roi(result, top_pct=0.2, annual_marketing_spend=100_000)

    assert abs(roi.lift_over_random) < 0.05  # should be small, not exactly zero (still one random draw)


def test_estimate_roi_positive_lift_for_perfect_model():
    actuals = [100, 80, 60, 0, 0, 0, 0, 0, 0, 0]
    predictions = actuals.copy()  # perfect ranking

    result = _make_result("Perfect", predictions, actuals)
    roi = estimate_roi(result, top_pct=0.2, annual_marketing_spend=100_000)

    assert roi.lift_over_random > 0
    assert roi.estimated_dollar_value > 0


def test_estimate_roi_dollar_value_scales_with_budget():
    actuals = [100, 80, 60, 0, 0, 0, 0, 0, 0, 0]
    predictions = actuals.copy()
    result = _make_result("Perfect", predictions, actuals)

    roi_small = estimate_roi(result, top_pct=0.2, annual_marketing_spend=10_000)
    roi_large = estimate_roi(result, top_pct=0.2, annual_marketing_spend=100_000)

    assert roi_large.estimated_dollar_value == pytest.approx(roi_small.estimated_dollar_value * 10)


def test_roi_summary_table_has_one_row_per_model():
    actuals = [100, 80, 60, 40, 20, 0, 0, 0, 0, 0]
    results = {
        "ModelA": _make_result("ModelA", actuals, actuals),
        "ModelB": _make_result("ModelB", list(reversed(actuals)), actuals),
    }
    table = build_roi_summary_table(results, top_pct=0.2, annual_marketing_spend=50_000)
    assert len(table) == 2
    assert set(table["model"]) == {"ModelA", "ModelB"}


def test_roi_summary_table_sorted_by_value_descending():
    actuals = [100, 80, 60, 40, 20, 0, 0, 0, 0, 0]
    results = {
        "GoodModel": _make_result("GoodModel", actuals, actuals),           # perfect ranking
        "BadModel": _make_result("BadModel", list(reversed(actuals)), actuals),  # worst possible ranking
    }
    table = build_roi_summary_table(results, top_pct=0.2, annual_marketing_spend=50_000)
    assert table.iloc[0]["model"] == "GoodModel"
