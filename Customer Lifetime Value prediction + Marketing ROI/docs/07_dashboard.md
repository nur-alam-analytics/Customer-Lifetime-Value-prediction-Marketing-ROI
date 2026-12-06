# 07 — The Client-Facing Dashboard

**Concepts used here:** presenting model comparisons, uncertainty and business limits in plain language.
**Source file:** `src/dashboard.py`

## The Dashboard's Purpose

A client should be able to understand the business question and the evidence without reading Python code. The dashboard therefore starts with the customer-level holdout, lets a visitor compare different review-capacity assumptions, and explains what the results can and cannot establish.

It is an interactive presentation of the saved benchmark, not a live customer scoring tool and not a campaign ROI calculator.

## Every Number Traces Back to a Saved Result

```python
@st.cache_data
def load_results():
    with open("results/training_summary.json") as f:
        summary = json.load(f)
    leaderboard_20 = pd.read_csv("results/leaderboard_top20.csv")
    ...
```

The dashboard reads the outputs produced by `python -m src.train`. It does not create illustrative benchmark metrics for presentation. Re-run the training pipeline to regenerate the result files before launching the dashboard.

## Compare Review-Capacity Assumptions

The selector compares the historical revenue captured by the top 10%, 20% or 30% of customers ranked by each model's predicted holdout spend.

This is a descriptive ranking exercise. The dashboard labels the highest observed capture in the selected comparison, but does not treat that model as a statistically proven or commercially superior winner. The model rankings can change with the selected threshold, and small differences should not be oversold.

## Show Uncertainty Carefully

The comparison chart displays customer-bootstrap 95% intervals for each model's revenue-capture share.

These are intervals for individual model estimates, not paired confidence intervals for differences between models. Their overlap or non-overlap is not, by itself, a formal test that two models are equivalent or different.

## Keep the Business Boundary Visible

Historical revenue capture is not incremental revenue, profit, marketing ROI or money saved. The benchmark does not observe campaign assignment, contact costs, contribution margin or a control-group outcome.

A commercial return estimate would require a defined intervention, relevant costs and margins, and incremental outcomes measured in a controlled experiment. The dashboard states this limitation directly beside the comparison.

## Dataset and Generalization

The underlying CDNOW transactions cover 1997–1998. Results describe this historical dataset and its calibration/holdout design. They do not establish performance on a modern Shopify store or any prospective client population. A current engagement would require validation on that business's own dated transaction data.

## Try It Yourself

```bash
python -m src.train
streamlit run src/dashboard.py
# opens at http://localhost:8501
```
