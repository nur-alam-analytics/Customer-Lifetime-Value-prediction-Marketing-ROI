# 10 — Forward-Chaining Temporal Backtest

## Why add another validation layer?

The original benchmark uses one 39-week future holdout and randomly separates
customers into model-training and test groups. That is a valid customer-level
holdout comparison, but all five model approaches are compared on the same
calendar period. Selecting the strongest result on that one period can make
the reported winner look better than it may perform in a later period.

This module adds a different question:

**Can models trained using earlier customer snapshots rank spend in a later,
untouched calendar period?**

## Evaluation design

The backtest uses a fixed 91-day prediction horizon. Each training example is
a customer snapshot built only from transactions available on its cutoff date.
Its label is that customer's spend during the following 91 days.

| Snapshot cutoff | Target window (exclusive start, inclusive end) | Use |
| --- | --- | --- |
| 1997-03-31 | 1997-04-01 to 1997-06-30 | Training |
| 1997-06-30 | 1997-07-01 to 1997-09-29 | Training |
| 1997-09-29 | 1997-09-30 to 1997-12-29 | Training |
| 1997-12-29 | 1997-12-30 to 1998-03-30 | Training |
| 1998-03-31 | 1998-04-01 to 1998-06-30 | Final temporal test |

All four training target windows end before the final test cutoff. A customer's
earlier outcomes can legitimately become part of their later feature history:
that information would be available to a business at the later scoring date.
No final-test-period transaction or label is used to fit the supervised models.

## Models

- Naive heuristic: a fixed purchase-rate and average-order-value baseline.
- BG/NBD + Gamma-Gamma: population parameters fitted only on transactions
  available by the final test cutoff.
- Linear Regression, Random Forest and XGBoost: fitted on the stacked earlier
  customer-snapshot examples and their completed 91-day outcomes.

The supervised models see repeated observations for some customers across
training snapshots. Customer IDs are not used as model features. The final
test contains one row per customer known by the test cutoff. This is an
**out-of-time evaluation of the existing customer base**, not an unseen-customer
experiment: customers may appear in both earlier training snapshots and the
later test population, with only information available at each historical
cutoff used in the corresponding features.

The stacked training panel gives each customer-snapshot row equal weight.
Customers represented in more historical snapshots therefore contribute more
training rows. This is a reasonable first customer-period design, but a
sensitivity analysis using snapshot-balanced or customer-balanced weights
would be a useful follow-up.

## Results from the 1998-04-01 to 1998-06-30 Test

The final temporal test contains 23,570 customers. 3,317 returned during
the 91-day window (14.07%), generating $213,330.48 in observed spend.

| Model | MAE | Spearman ρ | Top-20% revenue capture | Customer-bootstrap 95% CI |
| --- | ---: | ---: | ---: | ---: |
| BG/NBD + Gamma-Gamma | **$10.96** | 0.390 | **76.55%** | 74.58–78.39% |
| XGBoost | $12.71 | 0.391 | 76.45% | 74.61–78.31% |
| Naive heuristic | $13.21 | **0.420** | 75.72% | 73.80–77.61% |
| Random Forest | $14.86 | 0.385 | 74.55% | 72.50–76.47% |
| Linear Regression | $13.05 | 0.381 | 72.50% | 70.52–74.69% |

BG/NBD + Gamma-Gamma has the lowest MAE and the highest top-20% capture.
The simple heuristic has the strongest Spearman correlation. These rankings
illustrate why model choice should follow the decision metric. Individual
confidence intervals overlap, so they are not enough to claim that the
small BG/NBD lead over XGBoost is statistically clear; use the paired
bootstrap comparison output for that question.

Paired top-20% bootstrap differences (BG/NBD + Gamma-Gamma minus the
comparison model) are:

| Comparison | Difference | 95% paired interval | Interval excludes zero? |
| --- | ---: | ---: | --- |
| XGBoost | +0.10 pp | −0.98 to +1.32 pp | No |
| Naive heuristic | +0.83 pp | −0.06 to +1.85 pp | No |
| Random Forest | +2.00 pp | +1.09 to +2.99 pp | Yes |
| Linear Regression | +4.05 pp | +2.77 to +5.32 pp | Yes |

The paired intervals do not show a clear top-20% capture advantage for
BG/NBD over XGBoost or the simple heuristic in this one test period.
They do show a positive difference against Random Forest and Linear
Regression. These comparisons are not adjusted for trying multiple models
and should not be treated as proof of production superiority.

### Return behaviour by prior repeat frequency

| Calibration frequency | Customers | Share of test base | Holdout return rate (95% Wilson CI) | Share of holdout revenue |
| --- | ---: | ---: | ---: | ---: |
| 0 repeat purchases | 12,275 | 52.1% | 3.0% (2.7–3.3%) | 6.5% |
| 1 repeat purchase | 4,258 | 18.1% | 11.2% (10.2–12.1%) | 9.4% |
| 2–4 repeat purchases | 4,534 | 19.2% | 24.0% (22.8–25.3%) | 24.6% |
| 5+ repeat purchases | 2,503 | 10.6% | 55.4% (53.4–57.3%) | 59.5% |

Customers with five or more prior repeat purchases are 10.6% of the test
population but account for 59.5% of observed holdout spend. The group is
commercially important, but the result does not imply that every frequent
buyer needs a discount or retention incentive.

The return rate also declines across the four training windows: 22.8%,
18.0%, 17.8% and 16.3%, before reaching 14.1% in the final test. This
shows that the final evaluation takes place against a less active customer
base. The dataset does not establish why activity declined.

The 91-day results must not be compared directly with the original
39-week benchmark as if they were the same task: the prediction horizons
and calendar periods differ.

## Metrics

For each model, the script reports:

- MAE and RMSE for fixed-horizon spend.
- Spearman rank correlation between predicted and observed spend.
- Top-10%, top-20% and top-30% observed holdout revenue capture.
- Customer bootstrap 95% intervals for each revenue-capture estimate.
- Paired bootstrap differences at the top-20% threshold, using the same resampled customers for each model pair.
- Holdout return rates and revenue shares by calibration-period repeat-frequency segment, with Wilson intervals.

These are historical predictive metrics. Revenue capture is not incremental
campaign lift, profit, or ROI. The customer bootstrap intervals quantify
sampling uncertainty within this final test cohort; they do not remove
uncertainty from the limited number of calendar periods or establish
generalisation to a modern merchant.

## Run it

From the project root:

```bash
python -m src.temporal_backtest
pytest tests/test_temporal_backtest.py -q
```

Outputs:

- `results/temporal_backtest_metrics.csv`
- `results/temporal_backtest_predictions.csv`
- `results/temporal_backtest_summary.json`
- `results/temporal_backtest_comparisons.csv`
- `results/temporal_frequency_segments.csv`

The paired comparison is important when model capture estimates are close: overlapping individual confidence intervals are not a formal difference test. The paired bootstrap directly estimates the uncertainty in the difference at the same customer threshold.

The final test window ends in June 1998 because that is the end of the
available CDNOW transaction history. This is a stronger temporal check than
reusing the original 39-week holdout, but it is still a historical dataset
with a limited number of periods—not a substitute for validation on recent
Shopify merchant data.
