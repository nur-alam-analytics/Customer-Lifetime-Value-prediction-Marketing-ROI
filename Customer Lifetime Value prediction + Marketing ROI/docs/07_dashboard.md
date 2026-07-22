# 07 — The Client-Facing Dashboard

**Concepts used here:** none new — this is about PRESENTATION of results
already computed, not new analysis.
**Source file:** `src/dashboard.py`

## The Single Biggest Design Difference From an Engineering Portfolio Piece

A recruiter reads code. A client opens a dashboard, drags a slider, and
reads the answer to their own question in plain English. This is the
actual deliverable in a consulting engagement — the analysis behind it
matters, but it's not what closes the deal.

## Every Number Traces Back to a Real, Saved Result

```python
@st.cache_data
def load_results():
    with open("results/training_summary.json") as f:
        summary = json.load(f)
    ...
```

The dashboard doesn't recompute anything or fabricate illustrative
numbers for presentation — it reads the exact same
`results/training_summary.json` and `results/leaderboard_top*.csv` files
produced by `python -m src.train`, the same pipeline covered in every
other doc in this folder. If you re-run training with different
parameters, the dashboard reflects the new results automatically.

## The Interactive ROI Calculator

```python
annual_budget = budget_col.number_input("Annual marketing/retention budget ($)", ...)
top_pct = pct_col.select_slider("Target the top X% of customers by predicted value", ...)
```

Letting a client plug in THEIR OWN budget number, instead of showing a
single fixed example, is what turns "here's what we found" into "here's
what this means for YOU" — the difference between a report and a pitch.

## Showing Uncertainty, Not Just a Ranking

```python
fig2.add_trace(go.Bar(
    y=lb_sorted["model"], x=lb_sorted[capture_col], orientation="h",
    error_x=dict(type="data", ...),
))
```

Most vendor demos show a bar chart with no error bars — implying more
certainty than the underlying analysis actually supports. This dashboard
deliberately shows confidence intervals on every model's bar, and calls
out directly in the UI copy that overlapping intervals mean two models
should be treated as tied. This is a genuine differentiator: it signals
"we're not going to oversell you a marginal difference as a clear winner."

## Try It Yourself

```bash
streamlit run src/dashboard.py
# opens at http://localhost:8501
```
