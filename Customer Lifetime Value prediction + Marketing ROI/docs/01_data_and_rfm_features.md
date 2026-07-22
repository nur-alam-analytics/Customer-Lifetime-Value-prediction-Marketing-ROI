# 01 — The Data and RFM Feature Engineering

**Concepts used here:** RFM (Recency, Frequency, Monetary) analysis, data
validation.
**Source files:** `src/data_loader.py`, `src/rfm_features.py`

## Why This Dataset

We use CDNOW_master.txt — 69,659 real transactions from CDNOW, an online
CD retailer, spanning January 1997 to June 1998 (23,570 real customers).
This isn't an arbitrary choice: it's THE benchmark dataset in customer
lifetime value research (Fader, Hardie & Lee, 2005), which means our
results are directly comparable to a body of published academic and
industry work — not just internally consistent with themselves.

## What RFM Actually Captures

Three numbers turn out to explain most of what matters about a customer's
future value:

- **Recency** — how long ago was their last purchase? A customer who
  bought recently is more likely to buy again than one who hasn't
  purchased in a year.
- **Frequency** — how many times have they purchased? More purchases
  signals a stronger habit/relationship.
- **Monetary** — how much do they spend per purchase? Two equally frequent
  customers can be worth very different amounts.

We add a fourth, less obvious but essential feature: **T** (customer age —
how long we've had the opportunity to observe them). Without it, a
customer with 3 purchases in their first 30 days looks statistically
identical to one with 3 purchases over 300 days — but those are very
different signals about future behavior. `src/rfm_features.py` computes
all four directly from raw transactions.

## A Deliberate Design Decision: Frequency Excludes the First Purchase

```python
frequency = n_purchases - 1
```

Every customer's first purchase is what makes them a customer at all — it
doesn't yet signal a repeat-purchasing HABIT. A customer with exactly one
purchase has `frequency = 0`, not 1. This matches the standard convention
in the BTYD (Buy Till You Die) literature this dataset comes from, and
it's why you'll see `frequency=0` for the majority of customers in this
data — most people who buy once never buy again, which is itself an
important business fact this framework surfaces (see `docs/04`).

## Try It Yourself

```bash
python -m src.data_loader     # loads raw transactions, prints summary stats
python -m src.rfm_features     # computes RFM features, shows calibration/holdout split
```
