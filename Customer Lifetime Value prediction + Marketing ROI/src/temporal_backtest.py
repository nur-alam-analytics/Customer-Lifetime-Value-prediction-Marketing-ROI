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

from src.benchmark import bootstrap_gain_capture_ci, compute_gain_capture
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
    x_train = panel[ML_FEATURE_COLUMNS].copy()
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

    prediction_frame = x_test.copy()
    prediction_frame["actual_holdout_spend"] = y_test
    for name, pred in predictions.items():
        prediction_frame[f"predicted_{name}"] = pred.reindex(y_test.index)
    prediction_frame.index.name = "customer_id"

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "temporal_backtest_metrics.csv", index=False)
    prediction_frame.reset_index().to_csv(
        output / "temporal_backtest_predictions.csv", index=False
    )

    summary = {
        "evaluation_design": "forward-chaining customer-snapshot temporal backtest",
        "horizon_days": HORIZON_DAYS,
        "training_snapshots": training_snapshots,
        "training_rows": int(len(x_train)),
        "training_unique_customers": int(pd.concat(feature_frames, ignore_index=True)["customer_id"].nunique()),
        "test_cutoff": test_cutoff.date().isoformat(),
        "test_end": test_end.date().isoformat(),
        "test_customers": int(len(x_test)),
        "test_returning_customers": int((y_test > 0).sum()),
        "test_return_rate": float((y_test > 0).mean()),
        "test_revenue": float(y_test.sum()),
        "metrics_file": "temporal_backtest_metrics.csv",
        "predictions_file": "temporal_backtest_predictions.csv",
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
    return {"summary": summary, "metrics": metrics.to_dict(orient="records")}


if __name__ == "__main__":
    result = run_temporal_backtest()
    print(json.dumps(result, indent=2))
