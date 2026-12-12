"""Forward-chaining temporal backtest for fixed-horizon customer spend.

Training examples are historical customer snapshots. Each snapshot uses only
transactions available on its cutoff date and predicts the following 91 days.
All training target windows end before the final test cutoff. The final test
is one later, untouched 91-day period.

Run from the project root:
    python -m src.temporal_backtest
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.benchmark import bootstrap_gain_capture_ci, compare_gain_capture
from src.data_loader import load_raw_transactions
from src.models import (
    ML_FEATURE_COLUMNS,
    fit_bg_nbd_gamma_gamma,
    get_ml_regression_models,
    predict_naive_heuristic,
)
from src.rfm_features import compute_holdout_target, compute_rfm_features

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "raw" / "CDNOW_master.txt"
RESULTS = ROOT / "results"
HORIZON_DAYS = 91

# Four historical training snapshots. Their target windows are consecutive
# 91-day periods ending no later than the final test cutoff.
TRAIN_CUTOFFS = (
    "1997-03-31",
    "1997-06-30",
    "1997-09-29",
    "1997-12-29",
)
TEST_CUTOFF = "1998-03-31"


def build_snapshot(
    transactions: pd.DataFrame,
    cutoff_date: str | pd.Timestamp,
    horizon_days: int = HORIZON_DAYS,
) -> tuple[pd.DataFrame, pd.Series, pd.Timestamp, pd.Timestamp]:
    """Build RFM features at a cutoff and spend labels over the next horizon."""
    cutoff = pd.Timestamp(cutoff_date)
    end_date = cutoff + pd.Timedelta(days=horizon_days)
    calibration = transactions.loc[transactions["date"] <= cutoff].copy()
    future = transactions.loc[
        (transactions["date"] > cutoff) & (transactions["date"] <= end_date)
    ].copy()

    if calibration.empty:
        raise ValueError(f"No calibration transactions available by {cutoff.date()}.")
    if future.empty:
        raise ValueError(f"No target transactions available after {cutoff.date()}.")

    features = compute_rfm_features(calibration, cutoff)
    target = compute_holdout_target(future, features.index)
    if not features.index.equals(target.index):
        raise AssertionError("Feature and target customer indexes do not align.")
    return features, target, cutoff, end_date


def build_training_panel(
    transactions: pd.DataFrame,
    cutoff_dates: tuple[str, ...] = TRAIN_CUTOFFS,
    horizon_days: int = HORIZON_DAYS,
    final_test_cutoff: str = TEST_CUTOFF,
) -> tuple[pd.DataFrame, pd.Series, list[dict]]:
    """Stack earlier customer snapshots whose full labels predate final test."""
    test_cutoff = pd.Timestamp(final_test_cutoff)
    feature_frames = []
    target_frames = []
    snapshot_log = []

    for cutoff_text in cutoff_dates:
        features, target, cutoff, end_date = build_snapshot(
            transactions, cutoff_text, horizon_days
        )
        if end_date > test_cutoff:
            raise ValueError(
                f"Training target window ending {end_date.date()} overlaps "
                f"the final test cutoff {test_cutoff.date()}."
            )
        x = features[ML_FEATURE_COLUMNS].copy()
        x["customer_id"] = features.index.astype(str)
        x["snapshot_cutoff"] = cutoff
        y = target.rename("target_spend")
        feature_frames.append(x)
        target_frames.append(y)
        snapshot_log.append({
            "cutoff_date": cutoff.date().isoformat(),
            "target_start_exclusive": cutoff.date().isoformat(),
            "target_end_inclusive": end_date.date().isoformat(),
            "customers": int(len(features)),
            "returning_customers": int((target > 0).sum()),
            "target_revenue": float(target.sum()),
        })

    panel = pd.concat(feature_frames, ignore_index=True)
    targets = pd.concat(target_frames, ignore_index=True)
    x_train = panel[ML_FEATURE_COLUMNS + ["customer_id"]].copy()
    if x_train.isna().any().any() or targets.isna().any():
        raise ValueError("Training panel contains missing features or targets.")
    if (targets < 0).any():
        raise ValueError("Training spend targets must be non-negative.")
    return x_train, targets, snapshot_log


def _metrics(
    model_name: str,
    predictions: pd.Series,
    actuals: pd.Series,
    top_pcts: tuple[float, ...] = (0.10, 0.20, 0.30),
) -> dict:
    pred = np.asarray(predictions, dtype=float)
    actual = np.asarray(actuals, dtype=float)
    mae = float(np.mean(np.abs(pred - actual)))
    rmse = float(np.sqrt(np.mean((pred - actual) ** 2)))
    rho = stats.spearmanr(pred, actual).statistic
    row = {
        "model": model_name,
        "customers": len(actual),
        "mae": mae,
        "rmse": rmse,
        "spearman_corr": float(rho) if pd.notna(rho) else None,
    }
    for pct in top_pcts:
        estimate, low, high = bootstrap_gain_capture_ci(
            pd.Series(pred), pd.Series(actual), pct, n_bootstrap=1000, random_state=42
        )
        key = f"top{int(pct * 100)}pct"
        row[f"{key}_revenue_capture"] = estimate
        row[f"{key}_ci95_low"] = low
        row[f"{key}_ci95_high"] = high
    return row


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial return rate."""
    if total <= 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = z * np.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return float(centre - margin), float(centre + margin)


def frequency_segment_diagnostics(
    features: pd.DataFrame,
    actuals: pd.Series,
) -> pd.DataFrame:
    """Describe later-period outcomes by repeat frequency known at cutoff."""
    bands = [
        ("0 repeat purchases", features["frequency"].eq(0)),
        ("1 repeat purchase", features["frequency"].eq(1)),
        ("2-4 repeat purchases", features["frequency"].between(2, 4)),
        ("5+ repeat purchases", features["frequency"].ge(5)),
    ]
    total_revenue = float(actuals.sum())
    rows = []
    for label, mask in bands:
        ids = features.index[mask]
        group = actuals.reindex(ids)
        n = len(group)
        if n == 0:
            continue
        returned = int((group > 0).sum())
        low, high = wilson_interval(returned, n)
        revenue = float(group.sum())
        rows.append({
            "calibration_frequency_segment": label,
            "customers": n,
            "customer_share": n / len(features),
            "returning_customers": returned,
            "holdout_return_rate": returned / n,
            "return_rate_ci95_low": low,
            "return_rate_ci95_high": high,
            "actual_holdout_revenue": revenue,
            "holdout_revenue_share": revenue / total_revenue if total_revenue else 0.0,
            "mean_holdout_spend": float(group.mean()),
        })
    return pd.DataFrame(rows)


def paired_top20_comparisons(
    predictions: dict[str, pd.Series],
    actuals: pd.Series,
) -> pd.DataFrame:
    """Paired bootstrap comparisons against the strongest top-20% ranker."""
    reference = "BG/NBD+GammaGamma"
    rows = []
    for other in predictions:
        if other == reference:
            continue
        result = compare_gain_capture(
            predictions[reference].reindex(actuals.index),
            predictions[other].reindex(actuals.index),
            actuals,
            top_pct=0.20,
            n_bootstrap=1000,
            random_state=42,
        )
        rows.append({
            "reference_model": reference,
            "comparison_model": other,
            "top_pct": 0.20,
            "capture_difference_pp": result["diff"] * 100,
            "ci95_low_pp": result["ci_low"] * 100,
            "ci95_high_pp": result["ci_high"] * 100,
            "ci_excludes_zero": result["ci_excludes_zero"],
        })
    return pd.DataFrame(rows)


def run_temporal_backtest(
    data_path: str | Path = DEFAULT_DATA,
    output_dir: str | Path = RESULTS,
) -> dict:
    transactions = load_raw_transactions(data_path)
    x_train, y_train, training_snapshots = build_training_panel(transactions)

    x_test, y_test, test_cutoff, test_end = build_snapshot(
        transactions, TEST_CUTOFF, HORIZON_DAYS
    )
    if test_end > transactions["date"].max():
        raise ValueError("The final test horizon extends beyond available data.")

    predictions: dict[str, pd.Series] = {}
    predictions["NaiveHeuristic"] = predict_naive_heuristic(
        x_test, HORIZON_DAYS / 7
    )

    # Fit the probabilistic customer-base model using only transactions
    # available at the final test cutoff; the future target window is unseen.
    predictions["BG/NBD+GammaGamma"] = fit_bg_nbd_gamma_gamma(
        x_test, HORIZON_DAYS / 7
    )

    # Supervised models learn from earlier customer snapshots and their
    # subsequent 91-day outcomes. No final-test labels enter model fitting.
    for name, model in get_ml_regression_models(random_state=42).items():
        model.fit(x_train[ML_FEATURE_COLUMNS], y_train)
        values = np.maximum(model.predict(x_test[ML_FEATURE_COLUMNS]), 0)
        predictions[name] = pd.Series(values, index=x_test.index)

    metrics = pd.DataFrame([
        _metrics(name, pred.reindex(y_test.index), y_test)
        for name, pred in predictions.items()
    ]).sort_values("top20pct_revenue_capture", ascending=False)
    comparisons = paired_top20_comparisons(predictions, y_test)
    frequency_segments = frequency_segment_diagnostics(x_test, y_test)


    prediction_frame = x_test.copy()
    prediction_frame["actual_holdout_spend"] = y_test
    for name, pred in predictions.items():
        prediction_frame[f"predicted_{name}"] = pred.reindex(y_test.index)
    prediction_frame.index.name = "customer_id"

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "temporal_backtest_metrics.csv", index=False)
    comparisons.to_csv(output / "temporal_backtest_comparisons.csv", index=False)
    frequency_segments.to_csv(output / "temporal_frequency_segments.csv", index=False)
    prediction_frame.reset_index().to_csv(
        output / "temporal_backtest_predictions.csv", index=False
    )

    summary = {
        "evaluation_design": "forward-chaining customer-snapshot temporal backtest",
        "horizon_days": HORIZON_DAYS,
        "training_snapshots": training_snapshots,
        "training_rows": int(len(x_train)),
        "training_unique_customers": int(x_train["customer_id"].nunique()),
        "test_cutoff": test_cutoff.date().isoformat(),
        "test_end": test_end.date().isoformat(),
        "test_customers": int(len(x_test)),
        "test_returning_customers": int((y_test > 0).sum()),
        "test_return_rate": float((y_test > 0).mean()),
        "test_revenue": float(y_test.sum()),
        "metrics_file": "temporal_backtest_metrics.csv",
        "predictions_file": "temporal_backtest_predictions.csv",
        "comparisons_file": "temporal_backtest_comparisons.csv",
        "frequency_segments_file": "temporal_frequency_segments.csv",
        "interpretation": (
            "This is a later-calendar-period test. Supervised models are trained "
            "on earlier customer snapshots and subsequent outcomes; BG/NBD is fit "
            "only on transactions available at the final test cutoff. Results are "
            "historical evidence from CDNOW, not a modern merchant benchmark."
        ),
    }
    (output / "temporal_backtest_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "summary": summary,
        "metrics": metrics.to_dict(orient="records"),
        "paired_top20_comparisons": comparisons.to_dict(orient="records"),
        "frequency_segments": frequency_segments.to_dict(orient="records"),
    }


if __name__ == "__main__":
    result = run_temporal_backtest()
    print(json.dumps(result, indent=2))
