# 06 — Experiment Tracking with MLflow

**Concepts used here:** experiment tracking, reproducibility.
**Source file:** `src/train.py`

## Why It's Here, Even for a Client-Facing Project

MLflow tracking might seem like pure engineering overhead for a project
whose primary audience is a business stakeholder — but it directly serves
the client relationship too: when a client asks "what if we used a
different cutoff date, or a different targeting percentage?", having
every past run's parameters and results logged means you can answer that
question by pulling up a real number, not by re-running everything and
hoping you remember the old configuration correctly.

## What We Log

```python
mlflow.log_param("cutoff_date", args.cutoff_date)
mlflow.log_metric("mae", result.mae)
mlflow.log_metric(f"top{int(args.top_pct*100)}pct_capture", gc["estimate"])
mlflow.log_metric("ci_95_low", gc["ci_low"])
mlflow.log_metric("ci_95_high", gc["ci_high"])
```

Every model's parameters AND business metrics (not just statistical ones)
get logged as an independent, comparable run — including the confidence
interval bounds, so even browsing the MLflow UI you see the uncertainty
around a number, not a misleadingly precise point estimate.

## Viewing Results

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# open http://127.0.0.1:5000
```

## Try It Yourself

```bash
python -m src.train --top-pct 0.1    # try a different targeting threshold
python -m src.train --top-pct 0.3
```

Then open the MLflow UI and compare both runs side by side.
