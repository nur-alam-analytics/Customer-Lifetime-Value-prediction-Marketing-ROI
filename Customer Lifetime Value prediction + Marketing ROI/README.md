# Customer Value Benchmark — 39-Week Holdout Spend

**Which customers are most likely to generate future revenue over a defined
39-week horizon, and how well can different models rank them?**

This is a fixed-horizon customer-value prediction case study using a historical
CDNOW dataset. It is not a full lifetime-value forecast over an indefinite
customer relationship, and its targeting metrics are not causal marketing ROI.

![Python](https://img.shields.io/badge/python-3.12-blue)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-52%20tests-brightgreen)
![Dashboard](https://img.shields.io/badge/dashboard-Streamlit-red)

## The Business Problem

Most businesses spend their marketing and retention budget roughly evenly
across all customers — or worse, target based on gut feeling. But customer
value is never evenly distributed: a small fraction of customers typically
account for a large majority of future revenue. Knowing *which* customers
those are, before they've obviously proven it by spending a fortune, is
what turns a marketing budget from a blunt instrument into a scalpel.

This project answers three questions a real business would actually ask:

1. **Can we predict which customers will return and how much they'll spend over the next 39 weeks?**
2. **Do we need expensive, complex machine learning to do it — or would a
   simple spreadsheet formula get us most of the value?**
3. **How much historical holdout revenue is concentrated among the customers each model ranks highest?**

It's built on real transaction data (not synthetic), validated with the
methodology used in published customer lifetime value research (not just
an arbitrary train/test split), and delivered as an interactive dashboard
a non-technical stakeholder can use directly — not just a report.

**[📊 Interactive dashboard deployment instructions](#public-demo-streamlit-community-cloud)**

## The Data

69,659 real transactions from CDNOW (an online CD retailer), covering
January 1997–June 1998, 23,570 real customers. This is the actual
benchmark dataset used in foundational customer lifetime value research
(Fader, Hardie & Lee, 2005, "RFM and CLV: Using Iso-Value Curves for
Customer Base Analysis") — using it means our validation methodology and
results can be checked against a real body of published work, not just
trusted on faith.

## Methodology: Why This Isn't Just "Train a Model and Report Accuracy"

Every customer's history is split at a single date: **calibration**
(everything before) is used to build features; **holdout** (everything
after) is the ground truth every model tries to predict. This is the
correct way to validate a CLV model — evaluating on the future, not on
data the model implicitly saw. See
[`docs/02_calibration_holdout_methodology.md`](docs/02_calibration_holdout_methodology.md)
for the full reasoning, including a real, honest finding it surfaces: **of
23,570 customers, only 7,058 (30%) ever came back** — the reason targeting
matters at all.

## Real, Honest Benchmark Results

Three fundamentally different approaches were compared: a **naive
heuristic** (what a spreadsheet would compute), **BG/NBD + Gamma-Gamma**
(the industry-standard probabilistic model used in real CLV consulting
work), and **supervised ML regression** (Linear/Random Forest/XGBoost).
Every model was evaluated on the same customer-level holdout cohort, which
was not used to fit its parameters. However, this single holdout is also used
to compare and rank five model approaches. The reported top-ranked model's
performance is therefore subject to model-selection optimism; an additional
untouched test period or nested evaluation would be needed for an unbiased
final estimate after model selection.

### Revenue Captured by Targeting the Top 20% of Customers

| Model | MAE | Spearman ρ | Top-20% Revenue Capture | 95% CI |
| --- | --- | --- | --- | --- |
| **XGBoost** | $35.45 | 0.431 | **69.3%** | [66.2%, 71.8%] |
| Random Forest | $35.21 | 0.443 | 69.1% | [65.9%, 71.8%] |
| BG/NBD + Gamma-Gamma | **$31.62** | 0.423 | 68.4% | [65.3%, 71.1%] |
| Naive Heuristic | $40.83 | 0.468 | 67.9% | [64.5%, 70.5%] |
| Linear Regression | $36.49 | 0.423 | 65.4% | [61.9%, 68.5%] |

*Random targeting would capture ~20% of revenue by definition — every
model here captures more than 3x that.*

### The Honest, Non-Cherry-Picked Finding

**The saved benchmark shows only a small observed lead for XGBoost
over the naive heuristic at the top-20% threshold.** An earlier version
reported a paired-bootstrap p-value of 0.066, but that p-value was based
on an uncentred bootstrap sign count and has been withdrawn. The current
code reports the paired bootstrap interval for the difference instead.
At other targeting thresholds, the ranking shifts — at top 10%,
BG/NBD+Gamma-Gamma edges ahead; at top 30%, Random Forest and the naive
heuristic are essentially tied. **The practical differences between
approaches remain modest in this historical sample.**

The honest recommendation this supports: **a well-built RFM heuristic
captures most of the observed targeting advantage on its own.** The bigger win for
most businesses isn't which sophisticated model to buy — it's moving from
*no systematic targeting* to *any* systematic targeting at all. That's a
more useful, more trustworthy answer than an inflated "our ML beats
everything" pitch, and it's exactly the kind of finding a client should
be able to trust you to report even when it doesn't maximize the
appearance of your own value-add.

*(BG/NBD+Gamma-Gamma does have the best raw prediction accuracy — lowest
MAE and RMSE — even though it's not the top ranker for targeting
specifically. Different business questions favor different models; see
[`docs/03_model_approaches.md`](docs/03_model_approaches.md).)*

## What the Targeting Results Do—and Do Not—Show

On the held-out CDNOW customers, the models rank customers so that the
selected top 20% account for 65.4%–69.3% of observed holdout revenue.
This is a **historical revenue-concentration result**, not an estimate of
incremental revenue, marketing ROI, or money saved by changing campaign
targeting.

For example, XGBoost's 69.3% capture is 49.3 percentage points above the
20% random-selection reference. That describes how holdout revenue was
distributed among customers ranked by the model. It does **not** mean a
$100,000 marketing budget would generate $49,300 in added revenue.

A credible financial return estimate would need a defined intervention,
campaign and contact costs, contribution margin, a comparable control
group, and incremental outcomes measured in a controlled experiment.
The dashboard therefore reports the observed capture advantage in
percentage points—not a dollar ROI estimate. It also provides descriptive
calibration-period customer groups and a predicted-versus-observed spend
view by prediction decile, using only out-of-sample customer predictions.

## A Separate Forward-Chaining Temporal Test

The original 39-week holdout is retained as the primary historical model
comparison. A second evaluation trains supervised models on four earlier
customer snapshots and tests them on a later, untouched 91-day period:
**1 April–30 June 1998**. This test contains 23,570 customers; 3,317 returned
(14.1%), generating $213,330.48 in observed spend.

| Model | MAE | Spearman ρ | Top-20% revenue capture | 95% customer-bootstrap CI |
| --- | ---: | ---: | ---: | ---: |
| BG/NBD + Gamma-Gamma | **$10.96** | 0.390 | **76.55%** | 74.58–78.39% |
| XGBoost | $12.71 | 0.391 | 76.45% | 74.61–78.31% |
| Naive heuristic | $13.21 | **0.420** | 75.72% | 73.80–77.61% |
| Random Forest | $14.86 | 0.385 | 74.55% | 72.50–76.47% |
| Linear Regression | $13.05 | 0.381 | 72.50% | 70.52–74.69% |

A paired customer bootstrap shows that BG/NBD's top-20% capture lead over
XGBoost is only **0.10 percentage points** (95% interval: −0.98 to +1.32 pp);
its lead over the naive heuristic is **0.83 pp** (−0.06 to +1.85 pp).
Neither interval excludes zero. This is more informative than simply
comparing the models' individual confidence intervals.

The final-period segment analysis adds another business insight: customers
with five or more repeat purchases represented **10.6%** of the test base
but generated **59.5%** of holdout revenue. Meanwhile, the observed return
rate declined across the four training windows from 22.8% to 16.3%, then
reached 14.1% in the final test. This is evidence of changing customer
activity in this historical dataset; it does not establish the cause.

The 91-day results answer a different question from the original 39-week
holdout and should not be compared as if the horizons were identical.
The final test is one historical calendar period, not a modern Shopify
benchmark or a causal campaign experiment. See
[docs/10_temporal_backtest.md](docs/10_temporal_backtest.md) for the
evaluation design, paired comparisons and segment diagnostics.

## Architecture

```mermaid
flowchart TD
    A[data/raw/CDNOW_master.txt<br/>69,659 real transactions] --> B[data_loader.py<br/>validation]
    B --> C[rfm_features.py<br/>calibration/holdout temporal split]
    C --> D[models.py<br/>3 approaches: heuristic, BG/NBD+GG, ML regression]
    D --> E[benchmark.py<br/>customer-level train/test split<br/>+ customer-bootstrap CIs + paired difference interval]
    E --> F[targeting summary<br/>compare holdout revenue capture]
    E --> G[train.py<br/>orchestration + MLflow]
    G --> H[results/*.json, *.csv, best_model.pkl]
    H --> K[segment_diagnostics.py<br/>frequency, decile, capacity, audience overlap]
    K --> L[reproducible segment diagnostic outputs]
    G --> M[temporal_backtest.py<br/>four earlier snapshots, later 91-day test]
    M --> N[temporal metrics, predictions, paired comparisons and segment outputs]
    H --> I[dashboard.py<br/>Streamlit, client-facing]
    L --> I
    N --> I
    H --> J[MLflow UI<br/>experiment history]
```

## Project Structure

```
customer-ltv-benchmark/
├── data/raw/CDNOW_master.txt      # real transaction data
├── src/
│   ├── data_loader.py              # parsing + validation
│   ├── rfm_features.py             # RFM engineering + temporal split
│   ├── models.py                   # 3 modeling philosophies
│   ├── benchmark.py                # business metrics + bootstrap CIs
│   ├── segment_diagnostics.py      # repeat-frequency, decile and capacity diagnostics
│   ├── temporal_backtest.py        # forward-chaining 91-day temporal validation
│   ├── roi_calculator.py           # observed targeting advantage (not ROI)
│   ├── train.py                    # orchestration + MLflow
│   └── dashboard.py                # client-facing Streamlit app with segment, decile and temporal, paired-comparison and segment views
├── tests/                          # 52 tests: data validation, temporal
│                                    # leakage prevention, statistical
│                                    # logic (incl. a real bug's regression
│                                    # test), model behavior
├── docs/                           # methodology and analysis guides, including segment diagnostics
├── results/                        # leaderboard, holdout predictions and reproducible diagnostic outputs
├── .github/workflows/ci.yml
├── Dockerfile, docker-compose.yml
└── requirements.txt
```

## How to Run

### Local

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python -m src.train                  # runs the full benchmark, saves results/
python -m src.segment_diagnostics     # writes segment, decile and capacity diagnostics
python -m src.temporal_backtest        # evaluates on a later, untouched 91-day period
pytest tests/ -v                      # 52 tests

streamlit run src/dashboard.py        # the client-facing deliverable
# opens at http://localhost:8501
```

### Public Demo (Streamlit Community Cloud)

The app is configured to read its result files relative to the project folder, so it can run when the repository is deployed from its nested project directory.

To publish a public interactive demo:

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that can access this repository.
2. Select **Create app** and choose repository `nur-alam-analytics/Customer-Lifetime-Value-prediction-Marketing-ROI`.
3. Select branch `main`.
4. Set **Main file path** to `Customer Lifetime Value prediction + Marketing ROI/src/dashboard.py`.
5. In **Advanced settings**, select Python **3.12**, then deploy.

No API keys or secrets are required for this dashboard. The app reads the benchmark CSV and JSON files committed under `Customer Lifetime Value prediction + Marketing ROI/results/`.

### Docker

```bash
docker compose up --build
# Dashboard:  http://localhost:8501
# MLflow UI:  http://localhost:5000
```

(The dashboard reads the committed benchmark outputs in `results/`. To regenerate them locally, run `python -m src.train` first.)

## Tutorial Docs

1. [The Data and RFM Feature Engineering](docs/01_data_and_rfm_features.md)
2. [Calibration/Holdout Methodology (read this one closely)](docs/02_calibration_holdout_methodology.md)
3. [Three Modeling Philosophies](docs/03_model_approaches.md)
4. [Business Metrics and the Bootstrap — including a real bug we found](docs/04_business_metrics_and_bootstrap.md)
5. [Interpreting Revenue Capture and Its Limits](docs/05_roi_translation.md)
6. [Experiment Tracking with MLflow](docs/06_mlflow_tracking.md)
7. [The Client-Facing Dashboard](docs/07_dashboard.md)
8. [Testing Strategy and CI](docs/08_testing_and_ci.md)
9. [Customer Segment and Targeting Diagnostics](docs/09_segment_diagnostics.md)
10. [Forward-Chaining Temporal Backtest](docs/10_temporal_backtest.md)

## A Real Bug Found and Fixed While Building This

Worth reading if you want to see the actual debugging process, not just
the polished result: an early version of the bootstrap confidence
interval produced mathematically impossible bounds (e.g., "156% of
revenue captured"). The cause was a subtle pandas `.loc[]` behavior —
duplicate index labels from bootstrap resampling triggered a
cartesian-product expansion instead of a positional lookup, silently
inflating results. Full story, root cause, and the fix (switching to
positional numpy indexing) in
[`docs/04_business_metrics_and_bootstrap.md`](docs/04_business_metrics_and_bootstrap.md),
with a permanent regression test locking the fix in place.

## What I'd Improve With More Time

- **A live A/B test** comparing model-driven targeting against the status
  quo on a real, ongoing business — the strongest possible validation,
  beyond a historical holdout window.
- **Decision-specific segment treatment** — the new frequency-band diagnostics show that return behaviour and prediction bias vary by prior repeat history. A live engagement should add recency, margin and product-cycle signals before assigning treatments to high-value, at-risk and developing customers.
- **Cost-aware targeting** — this analysis assumes a fixed budget
  allocated by rank; a fuller model would incorporate the marginal cost of
  reaching each customer, not just their predicted value.
- **Recency-weighted retraining** — customer behavior in 1997-98 may not
  reflect a modern business; a production version would retrain
  regularly on recent data and monitor for drift.
- **A/B-testable creative, not just targeting** — WHO to target is half
  the problem; WHAT to offer them is the other half, outside this
  project's scope but the natural next engagement.

## License

MIT — see [LICENSE](LICENSE).
