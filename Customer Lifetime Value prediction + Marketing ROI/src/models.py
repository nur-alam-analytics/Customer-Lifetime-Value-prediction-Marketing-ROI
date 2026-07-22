"""
models.py

WHY THIS MODULE EXISTS
-----------------------
"Which CLV model should I use?" has a real, non-obvious answer that
depends on the business. This module implements three genuinely different
approaches so the benchmark can answer that question with evidence instead
of defaulting to whichever model the analyst happens to know:

  1. A NAIVE HEURISTIC -- what a business would do with a spreadsheet and
     no data science at all. Every other model must beat this to justify
     its complexity.
  2. BG/NBD + Gamma-Gamma -- the INDUSTRY-STANDARD probabilistic approach
     (Fader & Hardie), built specifically for the "many customers never
     come back" reality of transactional retail. This is what most real
     CLV consulting engagements actually ship.
  3. SUPERVISED ML REGRESSION -- treating holdout spend as a plain
     regression target and throwing standard ML models (Linear, Random
     Forest, XGBoost) at it, using the exact same RFM features.

Concepts used here: the Factory pattern (Python Mastery Handbook, Appendix
B1) applied to model families again, but for regression this time instead
of classification; probabilistic customer-base models vs. supervised ML
as two fundamentally different philosophies for the same prediction task.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from lifetimes import BetaGeoFitter, GammaGammaFitter


def predict_naive_heuristic(rfm: pd.DataFrame, holdout_weeks: float) -> pd.Series:
    """The 'spreadsheet baseline': assume each customer's future purchase
    rate matches their observed rate during calibration, multiplied by
    their average order value.

    predicted_holdout_spend = (frequency / T_weeks) * holdout_weeks * avg_order_value

    This is deliberately simple -- exactly what a business without any ML
    would compute in Excel. Every more sophisticated model in this
    benchmark needs to beat this by enough to justify its added complexity;
    if it can't, the honest recommendation is "don't bother."
    """
    T_weeks = (rfm["T"] / 7).replace(0, np.nan)
    purchase_rate_per_week = rfm["frequency"] / T_weeks
    predicted = purchase_rate_per_week.fillna(0) * holdout_weeks * rfm["avg_order_value"]
    return predicted.fillna(0).clip(lower=0)


def fit_bg_nbd_gamma_gamma(rfm: pd.DataFrame, holdout_weeks: float) -> pd.Series:
    """The industry-standard probabilistic CLV approach.

    BG/NBD (Beta-Geometric/Negative Binomial Distribution) models WHETHER
    and HOW OFTEN a customer will purchase again, allowing for customers
    who have permanently "dropped out" (churned) -- critical for a
    business like this one where most customers never return.

    Gamma-Gamma then separately models HOW MUCH they'll spend PER
    transaction, conditional on them purchasing at all. Multiplying the
    two gives an expected monetary value over the prediction horizon.

    This two-model combination is the actual, real approach used in
    published CLV research and a large share of real-world CLV consulting
    work -- not a synthetic strawman baseline.
    """
    # BG/NBD requires frequency > 0 customers for Gamma-Gamma's correlation
    # assumption to be meaningful; zero-frequency customers get a
    # separate, simple treatment below.
    repeat_customers = rfm[rfm["frequency"] > 0].copy()

    # Gamma-Gamma additionally requires STRICTLY POSITIVE monetary values --
    # it models spend with a Gamma distribution, which is undefined at zero.
    # In this data, exactly one repeat customer has monetary_value == 0.0
    # (almost certainly a $0 transaction record, e.g. a promotional item or
    # data artifact). Rather than silently dropping that real customer from
    # the analysis, we exclude them from the Gamma-Gamma FIT only and give
    # them the same population-average fallback used for frequency=0
    # customers below -- documented, deliberate handling of a real edge
    # case, not a workaround that quietly loses a customer.
    gamma_gamma_eligible = repeat_customers[repeat_customers["monetary_value"] > 0]

    bgf = BetaGeoFitter(penalizer_coef=0.001)
    bgf.fit(rfm["frequency"], rfm["recency"], rfm["T"])

    ggf = GammaGammaFitter(penalizer_coef=0.001)
    ggf.fit(gamma_gamma_eligible["frequency"], gamma_gamma_eligible["monetary_value"])

    predicted_purchases = bgf.conditional_expected_number_of_purchases_up_to_time(
        holdout_weeks * 7, rfm["frequency"], rfm["recency"], rfm["T"]
    )

    # Gamma-Gamma only predicts monetary value for eligible customers (repeat
    # purchasers with positive monetary value). Everyone else -- including
    # frequency=0 customers AND the rare zero-monetary-value edge case --
    # falls back to their own observed average order value, the standard
    # practice in the BTYD literature for customers Gamma-Gamma can't model.
    predicted_value = rfm["avg_order_value"].copy()
    predicted_value.loc[gamma_gamma_eligible.index] = ggf.conditional_expected_average_profit(
        gamma_gamma_eligible["frequency"], gamma_gamma_eligible["monetary_value"]
    )

    predicted_clv = predicted_purchases * predicted_value
    return predicted_clv.clip(lower=0)


def get_ml_regression_models(random_state: int = 42) -> dict:
    """Standard ML regression models, all predicting holdout spend
    directly from RFM features -- a fundamentally different philosophy
    from BG/NBD's probabilistic generative model. Neither approach is
    "correct" in the abstract; the benchmark determines which wins on
    THIS business's data.
    """
    return {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=8, random_state=random_state, n_jobs=-1
        ),
        "XGBoost": xgb.XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05, random_state=random_state
        ),
    }


ML_FEATURE_COLUMNS = ["frequency", "recency", "T", "monetary_value", "avg_order_value"]


if __name__ == "__main__":
    from src.data_loader import load_raw_transactions
    from src.rfm_features import split_calibration_holdout, compute_rfm_features, compute_holdout_target

    transactions = load_raw_transactions("data/raw/CDNOW_master.txt")
    split = split_calibration_holdout(transactions, "1997-09-30", "1998-06-30")
    rfm = compute_rfm_features(split.calibration_transactions, split.cutoff_date)
    holdout_target = compute_holdout_target(split.holdout_transactions, rfm.index)
    holdout_weeks = (split.holdout_end_date - split.cutoff_date).days / 7

    naive_pred = predict_naive_heuristic(rfm, holdout_weeks)
    print(f"Naive heuristic: predicted total = ${naive_pred.sum():,.0f}, actual = ${holdout_target.sum():,.0f}")

    bgnbd_pred = fit_bg_nbd_gamma_gamma(rfm, holdout_weeks)
    print(f"BG/NBD + Gamma-Gamma: predicted total = ${bgnbd_pred.sum():,.0f}, actual = ${holdout_target.sum():,.0f}")

    ml_models = get_ml_regression_models()
    X = rfm[ML_FEATURE_COLUMNS]
    for name, model in ml_models.items():
        model.fit(X, holdout_target)
        pred = model.predict(X)
        print(f"{name} (in-sample): predicted total = ${pred.sum():,.0f}")
