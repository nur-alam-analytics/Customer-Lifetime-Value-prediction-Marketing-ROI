# 08 — Testing Strategy and CI

**Concepts used here:** data validation tests, temporal-leakage-prevention
tests, statistical-logic tests against known-answer synthetic data,
regression tests for real bugs found during development.
**Source files:** `tests/`, `.github/workflows/ci.yml`

## 50 Tests, Six Different Jobs

### 1. Data validation (`test_data_loader.py`, 8 tests)

Confirm the raw transaction file parses into the shape every downstream
module assumes — including a check that the known, published customer
count (23,570) still matches, which would catch either a source-file
change or a parsing regression.

### 2. Temporal-leakage prevention (`test_rfm_features.py`, 9 tests)

The highest-stakes tests in this project. One of them manually recomputes
a sample customer's calibration-period spend directly from raw
transactions and confirms it matches what the pipeline produced — proof,
not just an assertion, that holdout data never leaks into calibration
features.

### 3. Statistical-logic tests against KNOWN answers (`test_benchmark.py`, 8 tests)

We don't test `compute_gain_capture()` only against our real, noisy CLV
results — we test it against constructed cases with a mathematically
KNOWN correct answer: a perfect model must capture exactly 100% of
revenue when all revenue is concentrated in the customers it correctly
identifies; a random-quality model must capture roughly (not exactly) the
targeted percentage. This is how you test statistics code without fooling
yourself into thinking "well, the numbers are noisy anyway."

One of these tests,
`test_gain_capture_ci_bounds_are_valid_probability`, is a **regression
test for a real bug** — the bootstrap CI once produced mathematically
impossible bounds above 1.0 (see `docs/04` for the full story). This test
exists specifically so that bug can never silently return.

### 4. Model-behavior tests (`test_models.py`, `test_roi_calculator.py`, 12 tests)

Confirm each model produces sane, valid output (non-negative predictions,
no NaNs, handles known edge cases like the Gamma-Gamma zero-monetary-value
case) — and that the ROI arithmetic is correct (dollar value scales
linearly with budget, a perfect model shows positive lift, etc.).

### 5. Segment-diagnostic tests (`test_segment_diagnostics.py`, 7 tests)

Check the new customer-frequency diagnostics against controlled examples:
segment partitions, Wilson return-rate intervals, revenue-share reconciliation,
monotonic targeting-capacity curves, decile coverage, audience overlap bounds
and duplicate-customer rejection.

### 6. Forward-chaining temporal tests (`test_temporal_backtest.py`, 6 tests)

Verify that each feature snapshot uses information available by its cutoff,
that target spend covers only the following fixed horizon, that training
labels finish before the final temporal test begins, and that invalid or
empty windows are rejected. These tests protect the time boundary that makes
the additional temporal evaluation meaningful.

## Why Tests Matter Even More for a Client-Facing Deliverable

If a bug like the bootstrap CI issue had shipped to a live client
dashboard, it wouldn't have crashed — it would have silently displayed
"this model captures 156% of your revenue," an obviously wrong number that
undermines trust in EVERYTHING else on the dashboard, including the parts
that were correct. Tests are what catch that before a client ever sees it.

## The CI Pipeline

```yaml
- name: Train the model (regenerates results/ for the test suite and dashboard)
  run: python -m src.train
- name: Run test suite
  run: pytest tests/ -v
```

Every push runs all 50 tests — the same
"don't skip tests that need a trained artifact" lesson learned in the
credit risk benchmark project, applied here from the start.

## Try It Yourself

```bash
pytest tests/ -v                        # all 50 tests
pytest tests/test_rfm_features.py -v     # just the leakage-prevention tests
pytest tests/test_benchmark.py -v        # includes the bootstrap regression test
```
