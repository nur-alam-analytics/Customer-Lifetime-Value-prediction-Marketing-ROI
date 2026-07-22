"""
train.py

WHY THIS MODULE EXISTS
-----------------------
The single entry point tying every module together: load transactions ->
split calibration/holdout -> compute RFM features -> benchmark every
model -> track results in MLflow -> save the winning model + a client-
ready ROI summary. Re-running this after any pipeline change automatically
re-evaluates which model wins, rather than trusting a stale assumption.

Usage:
    python -m src.train
    python -m src.train --top-pct 0.2 --annual-budget 100000
"""

import argparse
import json
from pathlib import Path

import joblib
import mlflow

from src.data_loader import load_raw_transactions
from src.rfm_features import split_calibration_holdout, compute_rfm_features, compute_holdout_target
from src.benchmark import run_full_benchmark, build_leaderboard, compare_gain_capture
from src.roi_calculator import build_roi_summary_table
from src.models import get_ml_regression_models, ML_FEATURE_COLUMNS


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and benchmark CLV prediction models")
    parser.add_argument("--data-path", type=str, default="data/raw/CDNOW_master.txt")
    parser.add_argument("--cutoff-date", type=str, default="1997-09-30")
    parser.add_argument("--holdout-end-date", type=str, default="1998-06-30")
    parser.add_argument("--top-pct", type=float, default=0.2)
    parser.add_argument("--annual-budget", type=float, default=100_000)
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
    print(f"\n=== Winner: {winner_name} ===")
    print(f"vs. runner-up ({runner_up_name}): diff={comparison['diff']:.4f}, "
          f"p={comparison['p_value']:.4f}, significant={comparison['significant']}")
    if not comparison["significant"]:
        print(f"NOTE: The lead is NOT statistically significant -- {winner_name} and "
              f"{runner_up_name} should be treated as roughly tied for this business.")

    print("\n=== Client-facing ROI summary ===")
    roi_table = build_roi_summary_table(results, top_pct=args.top_pct, annual_marketing_spend=args.annual_budget)
    print(roi_table.to_string(index=False))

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

    summary = {
        "winner": winner_name,
        "runner_up": runner_up_name,
        "winner_significantly_better": comparison["significant"],
        "leaderboard": leaderboard.to_dict(orient="records"),
        "total_holdout_revenue": float(holdout_target.sum()),
        "n_customers": int(len(rfm)),
        "n_customers_returned": int((holdout_target > 0).sum()),
    }
    with open("results/training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved results/training_summary.json")


if __name__ == "__main__":
    main()
