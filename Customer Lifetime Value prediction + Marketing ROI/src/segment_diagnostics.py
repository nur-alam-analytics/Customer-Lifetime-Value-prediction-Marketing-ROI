"""Reproducible diagnostics for out-of-sample CDNOW customer predictions.

Reads results/customer_level_holdout_predictions.csv and writes:
- frequency_segment_diagnostics.csv
- xgboost_capacity_curve.csv
- xgboost_decile_diagnostics.csv
- top20_audience_overlap.json

All diagnostics are descriptive of the saved customer-level test sample.
They are not causal campaign effects or proof of future performance.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results" / "customer_level_holdout_predictions.csv"
OUTPUT = ROOT / "results"

REQUIRED = {
    "customer_id", "frequency", "actual_holdout_spend",
    "predicted_XGBoost", "predicted_NaiveHeuristic",
}


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if total <= 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = z * np.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return (float(centre - margin), float(centre + margin))


def validate_predictions(df: pd.DataFrame) -> None:
    missing = REQUIRED.difference(df.columns)
    if missing:
        raise ValueError(f"Prediction file is missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Prediction file contains no customer rows.")
    if df["customer_id"].duplicated().any():
        raise ValueError("Expected one row per customer; duplicate customer_id found.")
    numeric = ["frequency", "actual_holdout_spend", "predicted_XGBoost", "predicted_NaiveHeuristic"]
    if df[numeric].isna().any().any():
        raise ValueError("Required diagnostic fields contain missing values.")
    if (df[["actual_holdout_spend", "predicted_XGBoost", "predicted_NaiveHeuristic"]] < 0).any().any():
        raise ValueError("Spend and prediction values must be non-negative.")


def frequency_segment_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    """Compare holdout outcomes across calibration-period repeat-frequency bands."""
    bands = [
        ("0 repeat purchases", df["frequency"].eq(0)),
        ("1 repeat purchase", df["frequency"].eq(1)),
        ("2-4 repeat purchases", df["frequency"].between(2, 4)),
        ("5+ repeat purchases", df["frequency"].ge(5)),
    ]
    total_revenue = float(df["actual_holdout_spend"].sum())
    rows = []
    for label, mask in bands:
        group = df.loc[mask]
        n = len(group)
        if n == 0:
            continue
        returned = int(group["actual_holdout_spend"].gt(0).sum())
        ci_low, ci_high = wilson_interval(returned, n)
        actual = float(group["actual_holdout_spend"].sum())
        predicted = float(group["predicted_XGBoost"].sum())
        rows.append({
            "calibration_frequency_segment": label,
            "customers": n,
            "customer_share": n / len(df),
            "returned_customers": returned,
            "holdout_return_rate": returned / n,
            "return_rate_ci95_low": ci_low,
            "return_rate_ci95_high": ci_high,
            "actual_holdout_revenue": actual,
            "holdout_revenue_share": actual / total_revenue if total_revenue else 0.0,
            "actual_mean_spend_per_customer": float(group["actual_holdout_spend"].mean()),
            "xgboost_predicted_total": predicted,
            "xgboost_total_bias": predicted - actual,
            "xgboost_bias_pct_of_actual": (predicted - actual) / actual if actual else np.nan,
            "xgboost_mae": float((group["predicted_XGBoost"] - group["actual_holdout_spend"]).abs().mean()),
        })
    return pd.DataFrame(rows)


def _ranked(df: pd.DataFrame, prediction_column: str) -> pd.DataFrame:
    # Customer ID is a deterministic secondary key if two predictions tie.
    return df.sort_values(
        [prediction_column, "customer_id"],
        ascending=[False, True],
        kind="mergesort",
    )


def capacity_curve(df: pd.DataFrame, prediction_column: str = "predicted_XGBoost") -> pd.DataFrame:
    total_revenue = float(df["actual_holdout_spend"].sum())
    ranked = _ranked(df, prediction_column)
    rows = []
    for pct in (0.10, 0.20, 0.30, 0.40, 0.50):
        n = max(1, int(len(ranked) * pct))
        selected = ranked.head(n)
        revenue = float(selected["actual_holdout_spend"].sum())
        rows.append({
            "model": prediction_column.replace("predicted_", ""),
            "targeted_customer_share": pct,
            "customers_selected": n,
            "holdout_revenue_captured": revenue,
            "holdout_revenue_capture_rate": revenue / total_revenue if total_revenue else 0.0,
            "selected_customer_return_rate": float(selected["actual_holdout_spend"].gt(0).mean()),
            "mean_actual_holdout_spend": float(selected["actual_holdout_spend"].mean()),
        })
    return pd.DataFrame(rows)


def decile_diagnostics(df: pd.DataFrame, prediction_column: str = "predicted_XGBoost") -> pd.DataFrame:
    ranked = _ranked(df, prediction_column).reset_index(drop=True)
    total_revenue = float(ranked["actual_holdout_spend"].sum())
    rows = []
    for i in range(10):
        start = (i * len(ranked)) // 10
        end = ((i + 1) * len(ranked)) // 10
        group = ranked.iloc[start:end]
        actual = float(group["actual_holdout_spend"].sum())
        rows.append({
            "prediction_rank_decile": i,
            "customers": len(group),
            "mean_predicted_spend": float(group[prediction_column].mean()),
            "mean_actual_spend": float(group["actual_holdout_spend"].mean()),
            "actual_return_rate": float(group["actual_holdout_spend"].gt(0).mean()),
            "actual_holdout_revenue": actual,
            "holdout_revenue_share": actual / total_revenue if total_revenue else 0.0,
        })
    return pd.DataFrame(rows)


def top20_overlap(df: pd.DataFrame) -> dict:
    n = max(1, int(len(df) * 0.20))
    xgb_ids = set(_ranked(df, "predicted_XGBoost").head(n)["customer_id"])
    heuristic_ids = set(_ranked(df, "predicted_NaiveHeuristic").head(n)["customer_id"])
    intersection = len(xgb_ids & heuristic_ids)
    union = len(xgb_ids | heuristic_ids)
    return {
        "evaluation_customers": len(df),
        "customers_per_top20_audience": n,
        "shared_customers": intersection,
        "share_of_each_audience_shared": intersection / n,
        "customers_selected_by_only_one_method": n - intersection,
        "jaccard_similarity": intersection / union if union else 0.0,
        "interpretation": (
            "Audience overlap is descriptive. Different selections do not establish "
            "that one audience creates more incremental revenue."
        ),
    }


def run(input_path: Path = INPUT, output_dir: Path = OUTPUT) -> dict:
    df = pd.read_csv(input_path)
    validate_predictions(df)
    output_dir.mkdir(parents=True, exist_ok=True)

    segments = frequency_segment_diagnostics(df)
    capacity = capacity_curve(df)
    deciles = decile_diagnostics(df)
    overlap = top20_overlap(df)

    segments.to_csv(output_dir / "frequency_segment_diagnostics.csv", index=False)
    capacity.to_csv(output_dir / "xgboost_capacity_curve.csv", index=False)
    deciles.to_csv(output_dir / "xgboost_decile_diagnostics.csv", index=False)
    (output_dir / "top20_audience_overlap.json").write_text(
        json.dumps(overlap, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "evaluation_customers": len(df),
        "holdout_returning_customers": int(df["actual_holdout_spend"].gt(0).sum()),
        "holdout_return_rate": float(df["actual_holdout_spend"].gt(0).mean()),
        "holdout_revenue": float(df["actual_holdout_spend"].sum()),
        "outputs": [
            "frequency_segment_diagnostics.csv",
            "xgboost_capacity_curve.csv",
            "xgboost_decile_diagnostics.csv",
            "top20_audience_overlap.json",
        ],
    }
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
