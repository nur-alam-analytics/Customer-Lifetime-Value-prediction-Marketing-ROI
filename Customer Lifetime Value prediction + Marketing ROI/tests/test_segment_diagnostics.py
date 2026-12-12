import pandas as pd
import pytest

from src.segment_diagnostics import (
    capacity_curve,
    decile_diagnostics,
    frequency_segment_diagnostics,
    top20_overlap,
    validate_predictions,
    wilson_interval,
)


@pytest.fixture
def sample_predictions():
    return pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "frequency": [0, 0, 1, 1, 2, 3, 4, 5, 6, 7],
        "actual_holdout_spend": [0, 10, 0, 20, 30, 0, 40, 50, 60, 70],
        "predicted_XGBoost": [1, 9, 2, 18, 25, 3, 35, 45, 55, 65],
        "predicted_NaiveHeuristic": [2, 8, 1, 19, 28, 4, 32, 48, 52, 68],
    })


def test_wilson_interval_is_bounded_and_contains_observed_rate():
    low, high = wilson_interval(7, 10)
    assert 0 <= low < 0.7 < high <= 1


def test_frequency_segments_partition_customers(sample_predictions):
    result = frequency_segment_diagnostics(sample_predictions)
    assert result["customers"].sum() == len(sample_predictions)
    assert result["calibration_frequency_segment"].tolist() == [
        "0 repeat purchases", "1 repeat purchase",
        "2-4 repeat purchases", "5+ repeat purchases",
    ]


def test_frequency_segments_report_return_rate_and_revenue_share(sample_predictions):
    result = frequency_segment_diagnostics(sample_predictions)
    assert result["holdout_return_rate"].between(0, 1).all()
    assert result["holdout_revenue_share"].sum() == pytest.approx(1.0)


def test_capacity_curve_is_monotonic_in_selected_customer_count(sample_predictions):
    result = capacity_curve(sample_predictions)
    assert result["customers_selected"].is_monotonic_increasing
    assert result["holdout_revenue_capture_rate"].is_monotonic_increasing


def test_decile_diagnostics_cover_all_customers(sample_predictions):
    result = decile_diagnostics(sample_predictions)
    assert len(result) == 10
    assert result["customers"].sum() == len(sample_predictions)


def test_top20_overlap_is_bounded(sample_predictions):
    result = top20_overlap(sample_predictions)
    assert 0 <= result["share_of_each_audience_shared"] <= 1
    assert result["shared_customers"] <= result["customers_per_top20_audience"]


def test_duplicate_customers_are_rejected(sample_predictions):
    sample_predictions.loc[1, "customer_id"] = 1
    with pytest.raises(ValueError, match="duplicate"):
        validate_predictions(sample_predictions)
