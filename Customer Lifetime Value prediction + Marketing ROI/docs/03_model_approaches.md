# 03 — Three Genuinely Different Modeling Philosophies

**Concepts used here:** the Factory pattern, probabilistic customer-base
models (BG/NBD, Gamma-Gamma) vs. supervised ML regression.
**Source file:** `src/models.py`

## Why Three Approaches, Not Just "The Best One"

A client doesn't just want a number — they want to know whether a complex
model is even WORTH the added complexity over something simpler. That
question only has an answer if you actually build and compare the simple
option too, not assume it would obviously lose.

### 1. The Naive Heuristic — What a Spreadsheet Would Do

```python
predicted = (frequency / T_weeks) * holdout_weeks * avg_order_value
```

Assume each customer's future purchase rate matches their past rate,
projected forward. No statistics, no ML — just what a reasonably capable
Excel user would compute. Every other model must beat this by enough to
justify its complexity, or the honest recommendation is "don't bother."

### 2. BG/NBD + Gamma-Gamma — The Industry-Standard Probabilistic Approach

This is a genuinely different philosophy from ML regression: instead of
learning a function that maps features to a spend prediction, BG/NBD
models the actual GENERATIVE PROCESS of customer behavior — including the
possibility that a customer has permanently stopped buying ("died," in the
model's terminology) versus is just between purchases. This distinction
matters enormously for a business like this one where most customers
never return: a model that can't represent "this customer is gone for
good" will systematically over-predict future spend for inactive
customers.

Gamma-Gamma separately models spend PER transaction, conditional on a
purchase happening at all — the two combine into an expected value over
any future time horizon.

This is real, standard practice — not a strawman. A large share of actual
CLV consulting work uses exactly this combination (via the `lifetimes`
Python package we use here, or equivalent R/other implementations).

### 3. Supervised ML Regression — Treat It Like Any Other Regression Problem

```python
model.fit(X_train[["frequency", "recency", "T", "monetary_value", "avg_order_value"]], y_train)
```

Linear Regression, Random Forest, and XGBoost, all predicting holdout
spend directly from the same RFM features. This philosophy makes no
assumptions about the underlying customer behavior process — it just
learns whatever function best maps features to the target, using
whatever patterns the training data contains.

## A Real Bug We Hit: Gamma-Gamma and Zero-Dollar Transactions

While building this, `GammaGammaFitter.fit()` crashed with
`"There exist non-positive (<= 0) values in the monetary_value vector."`
One repeat customer in this real dataset had a $0.00 transaction (likely a
promotional item or data artifact) — Gamma-Gamma's underlying distribution
assumption requires strictly positive values, mathematically.

The fix, visible in `src/models.py`: exclude that customer from the
Gamma-Gamma FIT specifically, but still give them a valid prediction via
the same population-average fallback used for customers with zero repeat
purchases. `tests/test_models.py::test_bg_nbd_gamma_gamma_handles_zero_
monetary_value_edge_case` locks this fix in place.

## Try It Yourself

```bash
python -m src.models
```
