"""
rfm_features.py

WHY THIS MODULE EXISTS
-----------------------
This is the CLV equivalent of the leakage-prevention discipline from a
classification pipeline -- except the leak here is TEMPORAL, not
cross-validation-fold-based. If you compute a customer's "frequency"
feature using their ENTIRE purchase history (including purchases that
happen after the point you're supposedly predicting from), you've built a
model that cheats by seeing the future. This is an extremely common,
easy-to-miss mistake in real CLV projects.

The fix, standard in the CLV/BTYD literature (Fader, Hardie & Lee 2005):
split each customer's history at a single CUTOFF DATE into:
  - CALIBRATION period (before the cutoff): compute RFM features from this,
    and ONLY this.
  - HOLDOUT period (after the cutoff): compute the ACTUAL revenue each
    customer generated here -- this is the ground truth every model in
    this project is trying to predict, using only calibration-period
    information.

Concepts used here: temporal train/test splitting, RFM (Recency,
Frequency, Monetary) features, why "T" (customer age) is a required
feature alongside frequency (a customer with 3 purchases in 4 weeks is a
very different signal than 3 purchases in 52 weeks).
"""

from dataclasses import dataclass

import pandas as pd


@dataclass
class CalibrationHoldoutSplit:
    """Holds the two halves of a temporal split, plus the cutoff itself --
    bundled together so no downstream code can accidentally mix them up."""
    calibration_transactions: pd.DataFrame
    holdout_transactions: pd.DataFrame
    cutoff_date: pd.Timestamp
    holdout_end_date: pd.Timestamp


def split_calibration_holdout(
    transactions: pd.DataFrame, cutoff_date: str, holdout_end_date: str | None = None
) -> CalibrationHoldoutSplit:
    """Split transactions into calibration (before cutoff) and holdout
    (after cutoff, up to holdout_end_date) periods.

    Following the standard CDNOW literature split: calibration ends
    1997-09-30 (39 weeks from the 1997-01-01 start), holdout runs to the
    end of available data (1998-06-30) -- roughly another 39 weeks. This
    exact split is what the original BTYD papers use, which lets our
    results be directly compared against published benchmarks.
    """
    cutoff = pd.Timestamp(cutoff_date)
    holdout_end = pd.Timestamp(holdout_end_date) if holdout_end_date else transactions["date"].max()

    calibration = transactions[transactions["date"] <= cutoff].copy()
    holdout = transactions[
        (transactions["date"] > cutoff) & (transactions["date"] <= holdout_end)
    ].copy()

    return CalibrationHoldoutSplit(
        calibration_transactions=calibration,
        holdout_transactions=holdout,
        cutoff_date=cutoff,
        holdout_end_date=holdout_end,
    )


def compute_rfm_features(calibration_transactions: pd.DataFrame, cutoff_date: pd.Timestamp) -> pd.DataFrame:
    """Compute RFM(+T) features for every customer, using ONLY calibration
    period transactions -- this is the anti-leakage boundary.

    Features:
      - frequency: number of REPEAT purchases in the calibration period
        (first purchase doesn't count -- it's what makes them a customer
        at all, not a sign of repeat behavior).
      - recency: age (in days) at their LAST calibration-period purchase,
        measured from their first purchase -- how recently were they
        active, within the window we can observe.
      - T: age (in days) of the customer at the cutoff date, measured from
        their first purchase -- how long we've had the opportunity to
        observe them. Essential context for interpreting frequency: 3
        purchases in 30 days signals something very different from 3
        purchases in 300 days.
      - monetary_value: average dollar value per REPEAT purchase in the
        calibration period (first purchase excluded, matching frequency).
      - avg_order_value: average dollar value across ALL calibration
        purchases (a simpler, more intuitive business metric, used by the
        heuristic baseline model).
    """
    rows = []
    for customer_id, group in calibration_transactions.groupby("customer_id"):
        group = group.sort_values("date")
        first_purchase = group["date"].iloc[0]
        last_purchase = group["date"].iloc[-1]
        n_purchases = len(group)

        frequency = n_purchases - 1  # repeat purchases only
        recency = (last_purchase - first_purchase).days
        T = (cutoff_date - first_purchase).days
        monetary_value = group["dollar_value"].iloc[1:].mean() if frequency > 0 else 0.0
        avg_order_value = group["dollar_value"].mean()

        rows.append({
            "customer_id": customer_id,
            "frequency": frequency,
            "recency": recency,
            "T": T,
            "monetary_value": monetary_value,
            "avg_order_value": avg_order_value,
            "calibration_total_spend": group["dollar_value"].sum(),
            "calibration_n_purchases": n_purchases,
        })

    return pd.DataFrame(rows).set_index("customer_id")


def compute_holdout_target(holdout_transactions: pd.DataFrame, all_customer_ids) -> pd.Series:
    """The ground-truth label every model is trying to predict: how much
    did each customer ACTUALLY spend during the holdout period?

    Customers with zero holdout transactions correctly get 0.0 -- most
    customers in a real business don't come back, and a good CLV model
    needs to predict that low value for them too, not just rank the
    active ones.
    """
    holdout_spend = holdout_transactions.groupby("customer_id")["dollar_value"].sum()
    return holdout_spend.reindex(all_customer_ids, fill_value=0.0)


if __name__ == "__main__":
    from src.data_loader import load_raw_transactions

    transactions = load_raw_transactions("data/raw/CDNOW_master.txt")
    split = split_calibration_holdout(transactions, cutoff_date="1997-09-30", holdout_end_date="1998-06-30")

    print(f"Calibration period: {transactions['date'].min().date()} to {split.cutoff_date.date()}")
    print(f"  {len(split.calibration_transactions):,} transactions")
    print(f"Holdout period: {split.cutoff_date.date()} to {split.holdout_end_date.date()}")
    print(f"  {len(split.holdout_transactions):,} transactions")

    rfm = compute_rfm_features(split.calibration_transactions, split.cutoff_date)
    print(f"\nRFM features computed for {len(rfm):,} customers")
    print(rfm.describe())

    holdout_target = compute_holdout_target(split.holdout_transactions, rfm.index)
    print(f"\nHoldout target: {(holdout_target > 0).sum():,} customers made a repeat purchase in holdout")
    print(f"Total holdout revenue: ${holdout_target.sum():,.2f}")
