# 07 — The Client-Facing Dashboard

**Concepts used here:** presenting model comparisons, uncertainty and business limits in plain language.
**Source files:** src/dashboard.py and src/train.py

## The Dashboard's Purpose

A client should be able to understand the business question and the evidence without reading Python code. The dashboard starts with the customer-level holdout, lets a visitor compare different review-capacity assumptions, and explains what the results can and cannot establish.

It is an interactive presentation of saved benchmark outputs, not a live customer scoring tool and not a campaign ROI calculator.

## Every Number Traces Back to a Saved Result

The training pipeline saves the summary and three targeting leaderboards:

- results/training_summary.json
- results/leaderboard_top10.csv
- results/leaderboard_top20.csv
- results/leaderboard_top30.csv

It also saves results/customer_level_holdout_predictions.csv. This file contains calibration-period RFM features, actual holdout spend and each model's predictions for the customer-level test cohort only. Those predictions are out of sample: the benchmark models were not fitted on these customers.

The dashboard reads these generated files. It does not invent example metrics for presentation. Run python -m src.train again after changing the data or pipeline.

## Compare Review-Capacity Assumptions

The selector compares the historical revenue captured by the top 10%, 20% or 30% of customers ranked by each model's predicted holdout spend.

This is a descriptive ranking exercise. The dashboard labels the highest observed capture in the selected comparison, but does not treat that model as a statistically proven or commercially superior winner. The model rankings can change with the selected threshold, and small differences should not be oversold.

## Customer Segment View

The customer-level test cohort is grouped using only information available at the calibration cutoff:

1. One-time / no repeat purchase: zero repeat purchases in the calibration period.
2. More recently active repeat buyer: at least one repeat purchase, with inactivity at or below the median among repeat buyers in the full calibration population.
3. Longer-inactive repeat buyer: at least one repeat purchase, with inactivity above that calibration-population median.

Inactivity is calculated as customer age at cutoff (T) minus the time from first to last calibration purchase (recency). The median threshold is calculated once from all repeat buyers in the calibration population and then applied unchanged to held-out customers. The split is a relative descriptive grouping, not a validated churn definition, customer value tier, or treatment recommendation. It must not be presented as a causal or prospective risk label.

The dashboard reports each group's size, observed holdout repeat rate, mean predicted spend and mean actual holdout spend. This helps a stakeholder see how customer histories relate to subsequent outcomes in this historical sample.

## Predicted vs. Observed Spend by Decile

Customers are sorted into up to ten groups using the selected model's out-of-sample predicted spend. For each group, the dashboard plots mean predicted spend against mean observed holdout spend for the same customers.

This is a descriptive calibration diagnostic. It can reveal whether predicted values systematically overstate or understate observed spend across the ranking. It does not establish that the model will be calibrated on a different retailer or a future period.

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
