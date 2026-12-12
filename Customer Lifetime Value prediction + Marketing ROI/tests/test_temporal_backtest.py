import pandas as pd
import pytest

from src.temporal_backtest import (
    HORIZON_DAYS,
    TEST_CUTOFF,
    TRAIN_CUTOFFS,
    build_snapshot,
    build_training_panel,
    frequency_segment_diagnostics,
    wilson_interval,
)


@pytest.fixture
def transactions():
    rows = []
    customers = ["A", "B", "C", "D"]
    dates = [
        "1997-01-05", "1997-02-10", "1997-04-15", "1997-06-15",
        "1997-07-20", "1997-09-10", "1997-10-15", "1997-12-10",
        "1998-01-15", "1998-03-15", "1998-04-20", "1998-06-15",
    ]
    for i, date in enumerate(dates):
        customer = customers[i % len(customers)]
        rows.append({
            "customer_id": customer,
            "date": pd.Timestamp(date),
            "quantity": 1,
            "dollar_value": float(20 + i),
        })
    return pd.DataFrame(rows)


def test_snapshot_uses_only_transactions_available_at_cutoff(transactions):
    x, y, cutoff, end = build_snapshot(
        transactions, "1997-06-30", horizon_days=HORIZON_DAYS
    )
    assert cutoff == pd.Timestamp("1997-06-30")
    assert end == pd.Timestamp("1997-09-29")
    assert (x["T"] >= 0).all()
    assert set(x.index).issubset(
        set(transactions.loc[transactions.date <= cutoff, "customer_id"])
    )


def test_snapshot_target_excludes_cutoff_day_and_includes_horizon_end(transactions):
    x, y, cutoff, end = build_snapshot(
        transactions, "1997-06-30", horizon_days=HORIZON_DAYS
    )
    expected = transactions.loc[
        (transactions.date > cutoff) & (transactions.date <= end)
    ].groupby("customer_id").dollar_value.sum()
    expected = expected.reindex(x.index, fill_value=0.0)
    pd.testing.assert_series_equal(y, expected, check_names=False)


def test_training_windows_end_before_final_test_cutoff(transactions):
    cutoffs = ("1997-03-31", "1997-06-30", "1997-09-29")
    x, y, log = build_training_panel(
        transactions,
        cutoff_dates=cutoffs,
        horizon_days=30,
        final_test_cutoff="1997-10-29",
    )
    assert len(x) == len(y)
    assert all(pd.Timestamp(row["target_end_inclusive"]) <= pd.Timestamp("1997-10-29")
               for row in log)


def test_training_panel_rejects_target_window_that_overlaps_test(transactions):
    with pytest.raises(ValueError, match="overlaps"):
        build_training_panel(
            transactions,
            cutoff_dates=("1997-06-30",),
            horizon_days=91,
            final_test_cutoff="1997-08-01",
        )


def test_snapshot_rejects_empty_future_window(transactions):
    with pytest.raises(ValueError, match="No target transactions"):
        build_snapshot(transactions, "1998-06-30", horizon_days=91)


def test_snapshot_returns_aligned_customer_features_and_targets(transactions):
    x, y, _, _ = build_snapshot(
        transactions, "1997-06-30", horizon_days=HORIZON_DAYS
    )
    assert x.index.equals(y.index)
    assert (y >= 0).all()



def test_wilson_interval_contains_observed_return_rate():
    low, high = wilson_interval(7, 10)
    assert 0 <= low < 0.7 < high <= 1


def test_temporal_frequency_segments_partition_customers_and_revenue():
    features = pd.DataFrame(
        {"frequency": [0, 0, 1, 2, 5, 6]},
        index=["a", "b", "c", "d", "e", "f"],
    )
    actuals = pd.Series(
        [0.0, 10.0, 20.0, 30.0, 40.0, 50.0],
        index=features.index,
    )
    result = frequency_segment_diagnostics(features, actuals)
    assert result["customers"].sum() == len(features)
    assert result["holdout_revenue_share"].sum() == pytest.approx(1.0)
    assert result["holdout_return_rate"].between(0, 1).all()
