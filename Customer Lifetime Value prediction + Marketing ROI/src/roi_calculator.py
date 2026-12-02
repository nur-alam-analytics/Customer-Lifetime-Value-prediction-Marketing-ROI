""" 
Legacy module filename retained for repository compatibility.

This module reports historical revenue-capture concentration on the
held-out customer sample. It does not calculate marketing ROI, incremental
revenue, profit, or financial return.
"""

from dataclasses import dataclass

import pandas as pd

from src.benchmark import ModelBenchmarkResult, compute_gain_capture


@dataclass
class TargetingSummary:
    model_name: str
    top_pct: float
    revenue_capture_pct: float
    random_reference_pct: float
    capture_advantage: float


def summarize_targeting(result: ModelBenchmarkResult, top_pct: float) -> TargetingSummary:
    """Summarize observed holdout revenue concentration for a ranked group.

    The difference from the random-selection reference is descriptive.
    It is not a causal campaign effect or a dollar-valued business return.
    """
    capture = compute_gain_capture(result.predictions, result.actuals, top_pct)
    return TargetingSummary(
        model_name=result.model_name,
        top_pct=top_pct,
        revenue_capture_pct=capture,
        random_reference_pct=top_pct,
        capture_advantage=capture - top_pct,
    )


def build_targeting_summary_table(
    results: dict[str, ModelBenchmarkResult], top_pct: float
) -> pd.DataFrame:
    """Build a comparison table of observed holdout capture advantage."""
    rows = []
    for name, result in results.items():
        summary = summarize_targeting(result, top_pct)
        rows.append({
            "model": name,
            "holdout_revenue_capture": summary.revenue_capture_pct,
            "random_reference": summary.random_reference_pct,
            "capture_advantage_pp": summary.capture_advantage * 100,
        })
    return pd.DataFrame(rows).sort_values("capture_advantage_pp", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    from src.data_loader import load_raw_transactions
    from src.rfm_features import split_calibration_holdout, compute_rfm_features, compute_holdout_target
    from src.benchmark import run_full_benchmark

    transactions = load_raw_transactions("data/raw/CDNOW_master.txt")
    split = split_calibration_holdout(transactions, "1997-09-30", "1998-06-30")
    rfm = compute_rfm_features(split.calibration_transactions, split.cutoff_date)
    holdout_target = compute_holdout_target(split.holdout_transactions, rfm.index)
    holdout_weeks = (split.holdout_end_date - split.cutoff_date).days / 7
    results = run_full_benchmark(rfm, holdout_target, holdout_weeks)

    print("=== Observed holdout revenue capture: top 20% of ranked customers ===")
    print(build_targeting_summary_table(results, top_pct=0.2).to_string(index=False))
