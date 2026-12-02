"""
Tests for descriptive customer-ranking summaries.
These tests deliberately do not convert historical revenue capture into
marketing ROI or dollar-valued incremental revenue.
"""

import pandas as pd

from src.benchmark import _build_result
from src.roi_calculator import summarize_targeting, build_targeting_summary_table


def _make_result(name, predictions, actuals):
    return _build_result(name, pd.Series(predictions), pd.Series(actuals))


def test_summary_reports_capture_and_random_reference_without_dollar_roi():
    actuals = [100, 80, 60, 0, 0, 0, 0, 0, 0, 0]
    result = _make_result("Perfect", actuals, actuals)
    summary = summarize_targeting(result, top_pct=0.2)

    assert summary.revenue_capture_pct == 1.0
    assert summary.random_reference_pct == 0.2
    assert summary.capture_advantage == 0.8
    assert not hasattr(summary, "estimated_dollar_value")


def test_random_quality_model_has_small_capture_advantage():
    import numpy as np
    rng = np.random.default_rng(0)
    actuals = rng.exponential(30, 2000)
    predictions = rng.permutation(actuals)
    result = _make_result("RandomSkill", predictions, actuals)
    summary = summarize_targeting(result, top_pct=0.2)

    assert abs(summary.capture_advantage) < 0.05


def test_targeting_table_has_one_row_per_model_and_ranks_by_capture_advantage():
    actuals = [100, 80, 60, 40, 20, 0, 0, 0, 0, 0]
    results = {
        "GoodModel": _make_result("GoodModel", actuals, actuals),
        "BadModel": _make_result("BadModel", list(reversed(actuals)), actuals),
    }
    table = build_targeting_summary_table(results, top_pct=0.2)

    assert len(table) == 2
    assert set(table["model"]) == {"GoodModel", "BadModel"}
    assert table.iloc[0]["model"] == "GoodModel"
    assert "capture_advantage_pp" in table.columns
    assert "estimated_added_value" not in table.columns
