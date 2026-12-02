# 04 — Business Metrics and the Bootstrap (Including a Real Bug We Found)

**Concepts used here:** train/test splitting by customer, gain/lift
analysis, bootstrap resampling for confidence intervals, paired
comparison testing.
**Source file:** `src/benchmark.py`

## Why MAE/RMSE Aren't the Real Question

"XGBoost has an MAE of $35.45" doesn't answer the question a business
actually has: **"if I use this model to decide who gets my marketing
budget, how much more revenue do I capture than targeting randomly?"**
That's a fundamentally different question from "how close are your dollar
predictions on average" — a model can have mediocre MAE and still be
excellent at RANKING customers correctly, which is what targeting
actually needs.

## The Gain-Capture Metric

```python
def compute_gain_capture(predictions, actuals, top_pct):
    n_top = int(len(predictions) * top_pct)
    top_positions = np.argsort(-predictions)[:n_top]
    return actuals[top_positions].sum() / actuals.sum()
```

Rank customers by PREDICTED value, take the top X%, and measure what
fraction of TOTAL ACTUAL revenue they represent. A model with zero
ranking skill would capture roughly X% (matching random selection); a
genuinely useful model captures substantially more. Our real results: all
models capture 65-78% of revenue by targeting just the top 20-30% of
customers — 3x+ better than random.

## A Real, Serious Bug We Found and Fixed

Here's the honest story, left in deliberately: the FIRST version of the
bootstrap confidence interval for this metric produced results like
`ci_low=1.24, ci_high=1.56` for a metric whose point estimate was 0.69.
**Those bounds are mathematically impossible** — gain-capture is a
fraction of total revenue and can never exceed 1.0 (100%).

The cause: bootstrap resampling "with replacement" necessarily creates
DUPLICATE customer IDs in each resampled set. When those duplicated IDs
were then used as pandas `.loc[]` labels, pandas doesn't do a positional
lookup — it does a **cartesian-product expansion**: if a label appears
twice in both the index and the lookup list, `.loc[]` returns all
matching combinations, silently multiplying (and massively inflating) the
summed value.

```python
# The exact bug, reproduced minimally:
s = pd.Series([10, 20, 30], index=['a', 'b', 'c'])
resampled = s.loc[['a', 'a', 'b']]        # correctly duplicates 'a': [10, 10, 20]
resampled.loc[['a', 'b']]                  # BUG: 'a' now matches 2 rows -> [10, 10, 20], not [10, 20]
```

**The fix:** work entirely with positional numpy array indexing
(`np.argsort`, integer position arrays) instead of pandas label-based
`.loc[]`, everywhere a bootstrap resample is involved. Positional indexing
is immune to this issue because positions, unlike labels, are never
ambiguous.

`tests/test_benchmark.py::test_gain_capture_ci_bounds_are_valid_probability`
exists specifically so this exact bug — CI bounds outside [0, 1] — can
never silently return. This is a good example of why testing statistical
code against KNOWN-ANSWER synthetic cases (not just your real, noisy
results) catches bugs that would otherwise ship silently.

## Paired Comparison: Is the "Best" Model Actually Better?

```python
comparison = compare_gain_capture(results["XGBoost"].predictions, results["NaiveHeuristic"].predictions, ...)
```

Same idea as the paired t-test in the credit risk benchmark project,
adapted for bootstrap resampling: compute the difference in gain-capture
using the SAME resampled customers for both models on each bootstrap
iteration, then check whether the resulting distribution of differences
excludes zero.

The saved comparison reports a small observed difference between
XGBoost and the naive heuristic. The earlier implementation also reported
a bootstrap sign-count p-value; that calculation did not construct a
null-centred reference distribution and should not be interpreted as a
valid inferential p-value. The benchmark now reports the paired bootstrap
interval for the difference and whether that interval crosses zero,
without presenting the old p-value as confirmatory evidence.

This remains a resampling summary on one historical customer holdout.
It does not establish that either targeting strategy would cause more
incremental revenue in a live campaign.

## Try It Yourself

```bash
python -m src.benchmark
pytest tests/test_benchmark.py -v
```
