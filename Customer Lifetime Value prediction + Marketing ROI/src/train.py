"""
train.py

WHY THIS MODULE EXISTS
-----------------------
The single entry point tying every module together: load transactions ->
split calibration/holdout -> compute RFM features -> benchmark every
model -> track results in MLflow -> save benchmark summaries and
customer-level out-of-sample predictions.

Usage:
    python -m src.train
    python -m src.train --top-pct 0.2
"""

import argparse
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd

from src.data_loader import load_raw_transactions
from src.rfm_features import split_calibration_holdout, compute_rfm_features, compute_holdout_target
from src.benchmark import run_full_benchmark, build_leaderboard, compare_gain_capture
from src.roi_calculator import build_targeting_summary_table
from src.models import get_ml_regression_models, ML_FEATURE_COLUMNS


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and benchmark CLV prediction models")
    parser.add_argument("--data-path", type=str, default="data/raw/CDNOW_master.txt")
    parser.add_argument("--cutoff-date", type=str, default="1997-09-30")
    parser.add_argument("--holdout-end-date", type=str, default="1998-06-30")
    parser.add_argument("--top-pct", type=float, choices=[0.1, 0.2, 0.3], default=0.2)
    parser.add_argument("--model-out", type=str, default="results/best_model.pkl")
    parser.add_argument("--mlflow-uri", type=str, default="sqlite:///mlflow.db")
    return parser


def main():
    args = build_arg_parser().parse_args()

    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment("customer-ltv-benchmark")

    print("Loading transactions and computing RFM features...")
    transactions = load_raw_transactions(args.data_path)
    split = split_calibration_holdout(transactions, args.cutoff_date, args.holdout_end_date)
    rfm = compute_rfm_features(split.calibration_transactions, split.cutoff_date)
    holdout_target = compute_holdout_target(split.holdout_transactions, rfm.index)
    holdout_weeks = (split.holdout_end_date - split.cutoff_date).days / 7

    print(f"Running benchmark across {len(rfm):,} customers...")
    results = run_full_benchmark(rfm, holdout_target, holdout_weeks)

    # Persist all three dashboard targeting thresholds from this same run.
    Path("results").mkdir(parents=True, exist_ok=True)
    for pct in [0.1, 0.2, 0.3]:
        build_leaderboard(results, top_pct=pct).to_csv(
            f"results/leaderboard_top{int(pct*100)}.csv", index=False
        )

    leaderboard = build_leaderboard(results, top_pct=args.top_pct)
    print(f"\n=== Leaderboard (top-{int(args.top_pct*100)}% revenue capture) ===")
    print(leaderboard.to_string(index=False))

    for name, result in results.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_param("model_family", name)
            mlflow.log_param("cutoff_date", args.cutoff_date)
            mlflow.log_metric("mae", result.mae)
            mlflow.log_metric("rmse", result.rmse)
            mlflow.log_metric("spearman_corr", result.spearman_corr)
            gc = result.gain_capture_pct[args.top_pct]
            mlflow.log_metric(f"top{int(args.top_pct*100)}pct_capture", gc["estimate"])
            mlflow.log_metric("ci_95_low", gc["ci_low"])
            mlflow.log_metric("ci_95_high", gc["ci_high"])

    winner_name = leaderboard.iloc[0]["model"]
    runner_up_name = leaderboard.iloc[1]["model"]
    comparison = compare_gain_capture(
        results[winner_name].predictions, results[runner_up_name].predictions,
        results[winner_name].actuals, top_pct=args.top_pct,
    )
    print(f"\n=== Highest observed capture: {winner_name} ===")
    print(f"Paired bootstrap difference: {comparison['diff']:.4f}")
    print(f"95% paired bootstrap interval: [{comparison['ci_low']:.4f}, {comparison['ci_high']:.4f}]")
    print(f"Interval excludes zero: {comparison['ci_excludes_zero']}")

    print("\n=== Observed holdout revenue-capture advantage (not ROI) ===")
    targeting_table = build_targeting_summary_table(results, top_pct=args.top_pct)
    print(targeting_table.to_string(index=False))

    # Save predictions only for the customer-level test cohort. These are
    # out-of-sample predictions from models that were not fit on these customers.
    test_ids = results[winner_name].actuals.index
    customer_results = rfm.loc[test_ids].copy()
    customer_results["actual_holdout_spend"] = results[winner_name].actuals
    for model_name, model_result in results.items():
        customer_results[f"predicted_{model_name}"] = model_result.predictions
    customer_results.index.name = "customer_id"
    Path("results").mkdir(parents=True, exist_ok=True)
    customer_results.reset_index().to_csv(
        "results/customer_level_holdout_predictions.csv", index=False
    )
    print(
        f"Saved out-of-sample customer predictions for {len(customer_results):,} "
        "held-out customers to results/customer_level_holdout_predictions.csv"
    )

    # Refit the winning model on ALL customers for deployment (only meaningful
    # for the ML regression models -- BG/NBD+GammaGamma and the naive
    # heuristic don't produce a single serializable "model" object the same way).
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    if winner_name in get_ml_regression_models():
        winner_model = get_ml_regression_models()[winner_name]
        winner_model.fit(rfm[ML_FEATURE_COLUMNS], holdout_target)
        joblib.dump(winner_model, args.model_out)
        print(f"\nSaved winning model ({winner_name}) to {args.model_out}")
    else:
        print(f"\n{winner_name} is not a serializable ML model (it's a probabilistic/heuristic "
              f"approach) -- see src/models.py to reproduce its predictions directly.")

    repeat_customer_mask = rfm["frequency"] > 0
    inactivity_days = (rfm["T"] - rfm["recency"]).clip(lower=0)
    repeat_buyer_inactivity_median = (
        float(inactivity_days.loc[repeat_customer_mask].median())
        if repeat_customer_mask.any()
        else 0.0
    )

    summary = {
        "winner": winner_name,
        "runner_up": runner_up_name,
        "leaderboard": leaderboard.to_dict(orient="records"),
        "total_holdout_revenue": float(holdout_target.sum()),
        "n_customers": int(len(rfm)),
        "n_customers_returned": int((holdout_target > 0).sum()),
        "repeat_buyer_inactivity_median_days": repeat_buyer_inactivity_median,
    }
    with open("results/training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved results/training_summary.json")


if __name__ == "__main__":
    main()
