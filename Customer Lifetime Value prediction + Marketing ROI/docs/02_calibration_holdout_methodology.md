# 02 — The Calibration/Holdout Methodology (Read This One Closely)

**Concepts used here:** temporal train/test splitting, the CLV-specific
form of data leakage.
**Source file:** `src/rfm_features.py`

## The Mistake This Prevents

Imagine computing a customer's "frequency" feature using their ENTIRE
purchase history — including purchases that happen AFTER the point in
time you're supposedly predicting from. You'd be building a model that
cheats by seeing the future. It would look excellent in development and
be useless in production, because in production, the future genuinely
hasn't happened yet.

This is the temporal equivalent of the cross-validation-fold leakage
covered in the credit risk benchmark project — same underlying mistake,
different mechanism.

## The Fix: One Cutoff Date, Two Periods

```python
split = split_calibration_holdout(transactions, cutoff_date="1997-09-30", holdout_end_date="1998-06-30")
```

- **Calibration period** (before the cutoff): every RFM feature is
  computed using ONLY these transactions.
- **Holdout period** (after the cutoff): we compute each customer's ACTUAL
  spend here — this is the ground truth every model tries to predict,
  using only calibration-period information.

This reproducible historical split uses calibration data through
1997-09-30 and holdout data through 1998-06-30, giving an approximately
39-week prediction horizon. It is a fixed-horizon customer-spend benchmark,
not a prediction of value over an indefinite customer lifetime. Results from
this single historical period should not be assumed to generalize to other
retailers or future market conditions.

## Why This Matters More Than It Might Seem

A model can look completely reasonable and still be silently cheating if
this boundary isn't enforced. For example: computing "average days between
purchases" using a customer's FULL history (calibration + holdout) instead
of calibration-only would inject holdout information into a supposedly
"pre-holdout" feature — a subtle bug that wouldn't throw an error, just
quietly inflate every model's apparent accuracy.

`tests/test_rfm_features.py` includes a test
(`test_rfm_features_use_only_calibration_data`) that manually recomputes a
sample customer's spend directly from raw transactions filtered to
calibration-only, and confirms it matches what the pipeline produced —
proof, not just an assertion, that no leakage occurs.

## The Honest Result This Split Reveals

```
23,570 customers had calibration-period activity
Only 7,058 (~30%) made ANY purchase during the holdout period
Total holdout revenue: $776,961
```

This is itself a valuable, honest business finding: most customers in
this business never come back after their calibration-period purchases.
That's exactly the reality CLV modeling exists to help with — knowing
*which* ~30% will return, and how much they'll spend, is what turns a
marketing budget from a blunt instrument into a targeted one.

## Try It Yourself

```bash
python -m src.rfm_features
pytest tests/test_rfm_features.py -v   # 9 tests, including the leakage-proof test
```
