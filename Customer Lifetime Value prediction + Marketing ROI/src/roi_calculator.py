"""
roi_calculator.py

WHY THIS MODULE EXISTS
-----------------------
"Spearman correlation = 0.43" means nothing to a business stakeholder.
"Targeting your top 20% of customers with this model captures $X more
revenue than targeting randomly, worth $Y at your current marketing
budget" is the sentence that actually gets a project approved or a client
signed. This module exists purely to do that translation -- it contains
no new modeling logic, only business-framing arithmetic on top of
benchmark.py's output.

Concepts used here: none new -- this is deliberately simple, on purpose.
The sophistication belongs in the modeling; the OUTPUT belongs in plain
business language.
"""

from dataclasses import dataclass

import pandas as pd

from src.benchmark import ModelBenchmarkResult, compute_gain_capture


@dataclass
class ROIEstimate:
    model_name: str
    top_pct: float
    revenue_capture_pct: float
    random_baseline_pct: float
    lift_over_random: float
    estimated_dollar_value: float


def estimate_roi(
    result: ModelBenchmarkResult, top_pct: float, annual_marketing_spend: float
) -> ROIEstimate:
    """Translate a model's gain-capture percentage into an estimated
    dollar value, framed against a hypothetical marketing budget.

    The core logic: if a business currently spends `annual_marketing_spend`
    targeting customers RANDOMLY (or with no systematic targeting at all),
    and switches to targeting the top `top_pct` of customers ranked by this
    model's predicted value, the REVENUE CAPTURED by that same spend
    increases by the model's lift over the random baseline.

    This is a simplified illustration, not a certified financial forecast
    -- it assumes the relationship between "revenue captured in this
    historical holdout window" and "marketing effectiveness" is roughly
    proportional, which is a reasonable first-order approximation for a
    pitch/scoping conversation, not a number to put in a board deck without
    further validation on the client's own data and business model.
    """
    revenue_capture_pct = compute_gain_capture(result.predictions, result.actuals, top_pct)
    random_baseline_pct = top_pct  # a random top_pct sample captures ~top_pct of total revenue, on average
    lift = revenue_capture_pct - random_baseline_pct

    estimated_dollar_value = annual_marketing_spend * lift

    return ROIEstimate(
        model_name=result.model_name,
        top_pct=top_pct,
        revenue_capture_pct=revenue_capture_pct,
        random_baseline_pct=random_baseline_pct,
        lift_over_random=lift,
        estimated_dollar_value=estimated_dollar_value,
    )


def build_roi_summary_table(
    results: dict[str, ModelBenchmarkResult], top_pct: float, annual_marketing_spend: float
) -> pd.DataFrame:
    """A client-ready table: one row per model, in plain business language."""
    rows = []
    for name, result in results.items():
        roi = estimate_roi(result, top_pct, annual_marketing_spend)
        rows.append({
            "model": name,
            "revenue_captured": f"{roi.revenue_capture_pct*100:.1f}%",
            "vs_random_targeting": f"{roi.random_baseline_pct*100:.1f}%",
            "lift": f"+{roi.lift_over_random*100:.1f} pts",
            "estimated_added_value": roi.estimated_dollar_value,
        })
    df = pd.DataFrame(rows).sort_values("estimated_added_value", ascending=False)
    df["estimated_added_value"] = df["estimated_added_value"].map(lambda v: f"${v:,.0f}")
    return df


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

    print("=== Example: $100,000/year retention marketing budget, targeting top 20% ===\n")
    table = build_roi_summary_table(results, top_pct=0.2, annual_marketing_spend=100_000)
    print(table.to_string(index=False))
