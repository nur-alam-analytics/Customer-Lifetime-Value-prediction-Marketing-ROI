# 09 — Customer Segment and Targeting Diagnostics

This diagnostic layer extends the original five-model benchmark using the
saved **customer-level out-of-sample predictions**. It does not refit the
models or change the original leaderboard. The evaluation file contains
7,071 test customers selected by the existing customer-level split.

## 1. The customer base behaves very differently by prior repeat frequency

Segments are defined using repeat purchases observed **before** the
calibration/holdout cutoff. Outcomes are measured only in the later holdout.
The table therefore describes out-of-sample behaviour, not a segment rule
built from future purchases.

| Calibration repeat frequency | Test customers | Share of test set | Holdout return rate (95% Wilson CI) | Share of holdout revenue |
| --- | ---: | ---: | ---: | ---: |
| 0 repeat purchases | 4,172 | 59.0% | 14.6% (13.6–15.7%) | 16.2% |
| 1 repeat purchase | 1,373 | 19.4% | 36.8% (34.3–39.4%) | 16.3% |
| 2–4 repeat purchases | 1,140 | 16.1% | 57.7% (54.8–60.6%) | 30.4% |
| 5+ repeat purchases | 386 | 5.5% | 82.4% (78.3–85.9%) | 37.1% |

The most striking commercial concentration is the 5+ repeat-purchase group:
only 5.5% of test customers, but 37.1% of observed holdout revenue. That
makes established repeat buyers an important audience to understand and
protect. It does **not** mean every customer in that group should receive a
discount; margin, recency, product cycle and treatment cost still matter.

The 0-repeat group is also commercially relevant. It represents 59.0% of
the test sample and still contributes 16.2% of holdout revenue. A blanket
exclusion of first-time buyers would therefore discard a meaningful part
of observed future spend. The 14.6% return rate suggests a more selective
approach, not a blanket campaign.

The 95% intervals above are Wilson intervals for each segment's holdout
return proportion. They quantify binomial sampling uncertainty within this
test sample; they do not address temporal drift or generalisation to other
retailers.

## 2. Prediction error is not uniform across customer segments

For XGBoost, aggregate predicted versus observed holdout spend is:

| Calibration repeat frequency | Actual holdout spend | XGBoost predicted spend | Aggregate bias |
| --- | ---: | ---: | ---: |
| 0 repeat purchases | $37,003 | $38,686 | +4.5% |
| 1 repeat purchase | $37,301 | $37,598 | +0.8% |
| 2–4 repeat purchases | $69,667 | $76,025 | +9.1% |
| 5+ repeat purchases | $84,949 | $76,810 | −9.6% |

Positive bias means the model predicted more spend than was observed.
Negative bias means it predicted less. XGBoost underestimates aggregate
spend in the highest-frequency segment by about $8,139, while overestimating
the 2–4 repeat-purchase segment by about $6,358. This is a useful calibration
diagnostic: an overall MAE or leaderboard score can hide where a model
systematically misses value.

These are segment-level aggregate comparisons on the saved test sample.
They are not a calibrated correction factor and should not be applied to
individual customer predictions without a new validation exercise.

## 3. Targeting capacity changes the revenue concentration

The XGBoost ranking captures a larger share of observed holdout revenue as
the selected audience expands:

| Customers selected | Customers | Holdout revenue captured |
| --- | ---: | ---: |
| Top 10% | 707 | 53.0% |
| Top 20% | 1,414 | 69.3% |
| Top 30% | 2,121 | 77.1% |
| Top 40% | 2,828 | 84.0% |
| Top 50% | 3,535 | 88.8% |

The top 10% has a 75.7% observed return rate (95% Wilson interval:
72.4–78.7%). This gives a merchant a practical way to discuss audience
capacity: a small, high-priority group versus a broader group that captures
more revenue but requires more contact capacity.

The table does not identify a profit-maximising threshold. That requires
contribution margin, campaign/contact cost, offer economics and an
experiment measuring incremental outcomes.

## 4. Does XGBoost select a different audience from the simple heuristic?

At the top-20% threshold, XGBoost and the naive heuristic share 1,184 of
their 1,414 selected customers: **83.7% overlap**. Each method therefore
selects 230 customers not selected by the other.

This is commercially useful context for the 1.4 percentage-point revenue
capture difference. The complex model changes part of the audience, but
the historical comparison does not prove those substitutions cause better
campaign outcomes. A controlled test would be needed to establish that.

## 5. Reproduce the diagnostics

From the project root:

\`\`\`bash
python -m src.segment_diagnostics
pytest tests/test_segment_diagnostics.py -q
\`\`\`

The script validates one row per customer and required non-negative values,
then writes:

- \`results/frequency_segment_diagnostics.csv\`
- \`results/xgboost_capacity_curve.csv\`
- \`results/xgboost_decile_diagnostics.csv\`
- \`results/top20_audience_overlap.json\`

The outputs are descriptive diagnostics from the existing saved test
predictions. A stronger next validation step would be a second untouched
temporal holdout (or rolling-origin evaluation) on a later period. The
current five-model leaderboard uses the same historical holdout for model
comparison, so its selected winner may be optimistic.
