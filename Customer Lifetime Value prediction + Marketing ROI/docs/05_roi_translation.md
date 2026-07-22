# 05 — Translating Model Performance into Business Value

**Concepts used here:** none new — this is deliberately simple arithmetic,
on purpose.
**Source file:** `src/roi_calculator.py`

## The Gap This Closes

A data scientist says "Spearman correlation = 0.43." A business owner
hears nothing actionable. This module exists purely to close that gap —
converting a statistical result into a sentence a non-technical
stakeholder can act on: **"targeting your top 20% of customers with this
model is worth an estimated $49,000/year on a $100,000 marketing budget."**

## The Logic, Deliberately Kept Simple

```python
lift = revenue_capture_pct - top_pct           # e.g., 0.693 - 0.20 = 0.493
estimated_dollar_value = annual_marketing_spend * lift
```

If a model captures 69.3% of revenue by targeting the top 20% of
customers, and random targeting would capture ~20% by definition, the
model's **lift** is 49.3 percentage points. Applied to a hypothetical
annual marketing budget, that lift becomes a dollar figure.

## An Explicit, Important Caveat

This is a **first-order illustration for a scoping conversation**, not a
certified financial forecast. The code says so directly, in a comment,
because overselling a simplified estimate as precise is exactly the kind
of overclaiming that damages trust with a real client. The real caveat:

- It assumes revenue captured in a HISTORICAL holdout window translates
  proportionally to REAL marketing effectiveness going forward — a
  reasonable first approximation, not a guarantee.
- It doesn't account for the actual COST of running more sophisticated
  targeting (data infrastructure, a data scientist's time, ongoing
  monitoring) — only the revenue side.
- Real validation would mean running an actual, live A/B test comparing
  model-driven targeting against the status quo — this dashboard's number
  is what MOTIVATES running that test, not a replacement for it.

Being upfront about what a number does and doesn't prove is itself part
of what makes a consulting engagement credible.

## Try It Yourself

```bash
python -m src.roi_calculator
```

Try changing `annual_marketing_spend` to a number relevant to a business
you're actually pitching — that's the entire point of this module.
