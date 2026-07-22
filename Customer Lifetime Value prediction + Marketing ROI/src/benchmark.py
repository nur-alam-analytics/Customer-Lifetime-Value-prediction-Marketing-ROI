"""
benchmark.py

WHY THIS MODULE EXISTS
-----------------------
Two evaluation mistakes are extremely common in real CLV projects, and this
module exists specifically to avoid both:

MISTAKE 1: Evaluating a model on the same customers it was trained on.
The `src.models` smoke test does exactly this (intentionally, as a fast
"does it run" check) and produces suspiciously perfect-looking numbers --
that's overfitting, not skill. Here, we split CUSTOMERS (not transactions)
into train/test sets, fit every model on train customers only, and
evaluate exclusively on held-out test customers.

MISTAKE 2: Reporting only statistical error metrics (MAE, RMSE) when the
actual business question is "if I target my marketing budget using this
model's ranking, how much more revenue do I capture than targeting
randomly?" That's a GAIN/LIFT metric, not a regression metric -- and it's
the number that actually matters to a business stakeholder, so we report
it front and center, not statistical accuracy alone.

Concepts used here: train/test splitting (applied to CLV rather than
classification), Spearman rank correlation (CLV models are used for
RANKING/targeting, not just point prediction -- rank quality matters more
than exact dollar accuracy), bootstrap resampling for confidence intervals
(a resampling-based alternative to the parametric CIs used in the credit
risk benchmark project -- appropriate here because gain-capture-% doesn't
have a simple closed-form standard error).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.models import (
    predict_naive_heuristic, fit_bg_nbd_gamma_gamma,
    get_ml_regression_models, ML_FEATURE_COLUMNS,
)


@dataclass
class ModelBenchmarkResult:
    model_name: str
    predictions: pd.Series          # predicted holdout spend, test customers only
    actuals: pd.Series               # actual holdout spend, same test customers
    mae: float
    rmse: float
    spearman_corr: float
    gain_capture_pct: dict           # {decile: % of actual revenue captured}


def _regression_metrics(predictions: pd.Series, actuals: pd.Series) -> dict:
    mae = float(np.mean(np.abs(predictions - actuals)))
    rmse = float(np.sqrt(np.mean((predictions - actuals) ** 2)))
    spearman_corr, _ = stats.spearmanr(predictions, actuals)
    return {"mae": mae, "rmse": rmse, "spearman_corr": float(spearman_corr)}


def compute_gain_capture(predictions: pd.Series, actuals: pd.Series, top_pct: float) -> float:
    """The core business metric: if you rank customers by PREDICTED value
    and target the top `top_pct` of them, what fraction of TOTAL ACTUAL
    revenue do you capture?

    A model with zero skill (random ranking) would capture roughly
    top_pct of total revenue on average. A useful model captures
    substantially MORE than top_pct -- that excess is the concrete,
    dollar-denominated value the model adds over not using it at all.

    Implementation note: this works on plain numpy arrays, aligned by
    POSITION, not on pandas Series .loc[] by label. That's a deliberate
    choice, not a style preference -- when this function is called during
    bootstrap resampling (below), the resampled data has DUPLICATE
    customer_id labels by construction (that's what "with replacement"
    means). pandas' .loc[] with duplicate labels does a cartesian-product
    expansion, not a positional lookup -- silently multiplying values and
    inflating the result. Working with numpy arrays by position sidesteps
    that pitfall entirely.
    """
    pred_arr = np.asarray(predictions)
    actual_arr = np.asarray(actuals)

    n_top = max(1, int(len(pred_arr) * top_pct))
    top_positions = np.argsort(-pred_arr)[:n_top]  # indices of the top predictions, by position

    captured = actual_arr[top_positions].sum()
    total = actual_arr.sum()
    return float(captured / total) if total > 0 else 0.0


def bootstrap_gain_capture_ci(
    predictions: pd.Series, actuals: pd.Series, top_pct: float,
    n_bootstrap: int = 1000, random_state: int = 42
) -> tuple[float, float, float]:
    """Bootstrap confidence interval on gain-capture-%: resample the test
    customers WITH REPLACEMENT many times, recompute the metric each time,
    and take the 2.5th/97.5th percentiles. This avoids assuming a specific
    sampling distribution for a metric (gain capture) that doesn't have a
    simple closed-form standard error, unlike the paired t-test used for
    F1 scores in the credit risk benchmark project.

    Resamples POSITIONAL indices into numpy arrays (not pandas labels) --
    see the note in compute_gain_capture() for why that distinction matters.
    """
    rng = np.random.default_rng(random_state)
    pred_arr = np.asarray(predictions)
    actual_arr = np.asarray(actuals)
    n = len(pred_arr)

    bootstrap_estimates = []
    for _ in range(n_bootstrap):
        sample_positions = rng.integers(0, n, size=n)  # positional resampling, not label-based
        bootstrap_estimates.append(
            compute_gain_capture(pred_arr[sample_positions], actual_arr[sample_positions], top_pct)
        )

    point_estimate = compute_gain_capture(pred_arr, actual_arr, top_pct)
    ci_low, ci_high = np.percentile(bootstrap_estimates, [2.5, 97.5])
    return point_estimate, float(ci_low), float(ci_high)


def run_full_benchmark(
    rfm: pd.DataFrame, holdout_target: pd.Series, holdout_weeks: float,
    test_size: float = 0.3, random_state: int = 42,
) -> dict[str, ModelBenchmarkResult]:
    """Run every model in the benchmark on a proper, held-out set of test
    customers -- the ML models are fit on train customers only; BG/NBD +
    Gamma-Gamma's population parameters are likewise fit on train
    customers only, so every model is evaluated on customers it never saw,
    for a fair, apples-to-apples comparison.
    """
    train_ids, test_ids = train_test_split(rfm.index, test_size=test_size, random_state=random_state)
    rfm_train, rfm_test = rfm.loc[train_ids], rfm.loc[test_ids]
    y_train, y_test = holdout_target.loc[train_ids], holdout_target.loc[test_ids]

    results = {}

    # 1. Naive heuristic -- no fitting; apply directly to test customers.
    naive_pred = predict_naive_heuristic(rfm_test, holdout_weeks)
    results["NaiveHeuristic"] = _build_result("NaiveHeuristic", naive_pred, y_test)

    # 2. BG/NBD + Gamma-Gamma -- fit population parameters on TRAIN
    # customers' calibration features only, then predict for test customers.
    # (lifetimes' fitters don't have a separate .predict() for new
    # customers using pre-fit parameters in the public API we use here, so
    # we fit fresh on train and score using the SAME fitted model object's
    # prediction methods against test customers' own RFM inputs -- the
    # population-level parameters themselves never see test customers'
    # holdout outcomes, which is what matters for a fair evaluation.)
    from lifetimes import BetaGeoFitter, GammaGammaFitter
    bgf = BetaGeoFitter(penalizer_coef=0.001)
    bgf.fit(rfm_train["frequency"], rfm_train["recency"], rfm_train["T"])

    repeat_train = rfm_train[(rfm_train["frequency"] > 0) & (rfm_train["monetary_value"] > 0)]
    ggf = GammaGammaFitter(penalizer_coef=0.001)
    ggf.fit(repeat_train["frequency"], repeat_train["monetary_value"])

    predicted_purchases = bgf.conditional_expected_number_of_purchases_up_to_time(
        holdout_weeks * 7, rfm_test["frequency"], rfm_test["recency"], rfm_test["T"]
    )
    predicted_value = rfm_test["avg_order_value"].copy()
    eligible_test = rfm_test[(rfm_test["frequency"] > 0) & (rfm_test["monetary_value"] > 0)]
    if len(eligible_test) > 0:
        predicted_value.loc[eligible_test.index] = ggf.conditional_expected_average_profit(
            eligible_test["frequency"], eligible_test["monetary_value"]
        )
    bgnbd_pred = (predicted_purchases * predicted_value).clip(lower=0)
    results["BG/NBD+GammaGamma"] = _build_result("BG/NBD+GammaGamma", bgnbd_pred, y_test)

    # 3. ML regression models -- fit on train customers, predict test.
    ml_models = get_ml_regression_models(random_state=random_state)
    X_train, X_test = rfm_train[ML_FEATURE_COLUMNS], rfm_test[ML_FEATURE_COLUMNS]
    for name, model in ml_models.items():
        model.fit(X_train, y_train)
        pred = pd.Series(model.predict(X_test), index=rfm_test.index).clip(lower=0)
        results[name] = _build_result(name, pred, y_test)

    return results


def _build_result(name: str, predictions: pd.Series, actuals: pd.Series) -> ModelBenchmarkResult:
    metrics = _regression_metrics(predictions, actuals)
    gain_capture = {}
    for top_pct in [0.1, 0.2, 0.3]:
        point, low, high = bootstrap_gain_capture_ci(predictions, actuals, top_pct)
        gain_capture[top_pct] = {"estimate": point, "ci_low": low, "ci_high": high}
    return ModelBenchmarkResult(
        model_name=name, predictions=predictions, actuals=actuals,
        mae=metrics["mae"], rmse=metrics["rmse"], spearman_corr=metrics["spearman_corr"],
        gain_capture_pct=gain_capture,
    )


def compare_gain_capture(
    predictions_a: pd.Series, predictions_b: pd.Series, actuals: pd.Series, top_pct: float,
    n_bootstrap: int = 1000, random_state: int = 42
) -> dict:
    """Paired bootstrap comparison: is model A's gain-capture actually
    better than model B's, or within the noise? Uses the SAME resampled
    positions for both models on each bootstrap iteration (paired,
    matching the paired-t-test logic from the credit risk benchmark
    project) -- this answers "is the difference real?" directly, rather
    than requiring the reader to eyeball two separate, potentially
    overlapping confidence intervals.
    """
    rng = np.random.default_rng(random_state)
    pred_a_arr, pred_b_arr = np.asarray(predictions_a), np.asarray(predictions_b)
    actual_arr = np.asarray(actuals)
    n = len(actual_arr)

    diffs = []
    for _ in range(n_bootstrap):
        sample_positions = rng.integers(0, n, size=n)
        gc_a = compute_gain_capture(pred_a_arr[sample_positions], actual_arr[sample_positions], top_pct)
        gc_b = compute_gain_capture(pred_b_arr[sample_positions], actual_arr[sample_positions], top_pct)
        diffs.append(gc_a - gc_b)

    diffs = np.array(diffs)
    point_diff = compute_gain_capture(pred_a_arr, actual_arr, top_pct) - \
                 compute_gain_capture(pred_b_arr, actual_arr, top_pct)
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    # A bootstrap-based "p-value": twice the fraction of bootstrap differences
    # on the opposite side of zero from the point estimate -- the standard
    # bootstrap analogue of a two-sided significance test.
    p_value = 2 * min((diffs >= 0).mean(), (diffs <= 0).mean())

    return {
        "diff": float(point_diff), "ci_low": float(ci_low), "ci_high": float(ci_high),
        "p_value": float(min(p_value, 1.0)), "significant": bool(ci_low > 0 or ci_high < 0),
    }


def build_leaderboard(results: dict[str, ModelBenchmarkResult], top_pct: float = 0.2) -> pd.DataFrame:
    rows = []
    for name, result in results.items():
        gc = result.gain_capture_pct[top_pct]
        rows.append({
            "model": name,
            "MAE": round(result.mae, 2),
            "RMSE": round(result.rmse, 2),
            "spearman_corr": round(result.spearman_corr, 3),
            f"top{int(top_pct*100)}pct_revenue_capture": round(gc["estimate"], 4),
            "ci_95_low": round(gc["ci_low"], 4),
            "ci_95_high": round(gc["ci_high"], 4),
        })
    df = pd.DataFrame(rows).sort_values(f"top{int(top_pct*100)}pct_revenue_capture", ascending=False)
    return df.reset_index(drop=True)


if __name__ == "__main__":
    from src.data_loader import load_raw_transactions
    from src.rfm_features import split_calibration_holdout, compute_rfm_features, compute_holdout_target

    transactions = load_raw_transactions("data/raw/CDNOW_master.txt")
    split = split_calibration_holdout(transactions, "1997-09-30", "1998-06-30")
    rfm = compute_rfm_features(split.calibration_transactions, split.cutoff_date)
    holdout_target = compute_holdout_target(split.holdout_transactions, rfm.index)
    holdout_weeks = (split.holdout_end_date - split.cutoff_date).days / 7

    results = run_full_benchmark(rfm, holdout_target, holdout_weeks)

    print("\n=== Leaderboard (ranked by top-20% revenue capture) ===")
    leaderboard = build_leaderboard(results, top_pct=0.2)
    print(leaderboard.to_string(index=False))

    print(f"\nA random-targeting baseline would capture ~20.0% of revenue by definition.")
    print(f"The gap above 20% is the concrete value each model adds over guessing.")

    print("\n=== Is XGBoost actually better than the naive heuristic? ===")
    comparison = compare_gain_capture(
        results["XGBoost"].predictions, results["NaiveHeuristic"].predictions,
        results["XGBoost"].actuals, top_pct=0.2,
    )
    print(f"Difference in top-20% revenue capture: {comparison['diff']:.4f}")
    print(f"95% CI on difference: [{comparison['ci_low']:.4f}, {comparison['ci_high']:.4f}]")
    print(f"Bootstrap p-value: {comparison['p_value']:.4f}")
    print(f"Statistically significant: {comparison['significant']}")
