"""
dashboard.py

WHY THIS MODULE EXISTS
-----------------------
A recruiter reads code. A CLIENT reads a dashboard. This is the single
biggest design difference between this project and the credit-risk
benchmarking framework: the primary deliverable here is something a
non-technical stakeholder can open, click around in, and understand
without reading a line of Python -- exactly what actually gets a
freelance/consulting engagement signed.

Every number shown here traces back to a real, saved benchmark result
(results/training_summary.json, results/leaderboard_top*.csv) -- nothing
on this dashboard is fabricated for presentation; it's the same pipeline
covered in the tutorial docs, just surfaced for a business audience
instead of an engineering one.

Run with:
    streamlit run src/dashboard.py
"""

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Customer LTV Benchmark", layout="wide", page_icon="📈")


@st.cache_data
def load_results():
    with open("results/training_summary.json") as f:
        summary = json.load(f)
    leaderboard_20 = pd.read_csv("results/leaderboard_top20.csv")
    leaderboard_10 = pd.read_csv("results/leaderboard_top10.csv")
    leaderboard_30 = pd.read_csv("results/leaderboard_top30.csv")
    return summary, {0.1: leaderboard_10, 0.2: leaderboard_20, 0.3: leaderboard_30}


def main():
    summary, leaderboards = load_results()

    st.title("📈 Customer Lifetime Value Benchmark")
    st.caption(
        "Which model best predicts which customers are worth investing marketing budget in — "
        "benchmarked with a proper held-out validation methodology, not just a demo."
    )

    # --- Top-line business metrics ---
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers Analyzed", f"{summary['n_customers']:,}")
    col2.metric("Repeat Purchasers", f"{summary['n_customers_returned']:,}",
                f"{summary['n_customers_returned']/summary['n_customers']*100:.1f}% of customers")
    col3.metric("Revenue in Validation Window", f"${summary['total_holdout_revenue']:,.0f}")
    col4.metric("Best Model", summary["winner"])

    st.divider()

    # --- Interactive ROI calculator ---
    st.subheader("💰 What's This Worth to Your Business?")
    st.write(
        "Enter your own annual marketing/retention budget below to see the estimated "
        "value of targeting customers by predicted lifetime value, instead of targeting randomly."
    )

    budget_col, pct_col = st.columns(2)
    annual_budget = budget_col.number_input(
        "Annual marketing/retention budget ($)", min_value=1000, value=100_000, step=5000
    )
    top_pct = pct_col.select_slider(
        "Target the top X% of customers by predicted value", options=[0.1, 0.2, 0.3], value=0.2,
        format_func=lambda x: f"{int(x*100)}%"
    )

    lb = leaderboards[top_pct]
    capture_col = [c for c in lb.columns if "revenue_capture" in c][0]
    lb = lb.copy()
    lb["lift_over_random"] = lb[capture_col] - top_pct
    lb["estimated_added_value"] = lb["lift_over_random"] * annual_budget
    lb_display = lb.sort_values("estimated_added_value", ascending=False)

    best_row = lb_display.iloc[0]
    st.success(
        f"**Using {best_row['model']}** to target your top {int(top_pct*100)}% of customers "
        f"captures an estimated **{best_row[capture_col]*100:.1f}% of revenue** "
        f"(vs. {int(top_pct*100)}% from random targeting) — "
        f"worth an estimated **${best_row['estimated_added_value']:,.0f}/year** "
        f"in better-targeted spend on a ${annual_budget:,.0f} budget."
    )

    fig = px.bar(
        lb_display, x="model", y="estimated_added_value",
        title=f"Estimated Added Value by Model (targeting top {int(top_pct*100)}%)",
        labels={"estimated_added_value": "Estimated Added Value ($)", "model": "Model"},
        color="estimated_added_value", color_continuous_scale="Blues",
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # --- Model comparison detail ---
    st.subheader("🔍 Model Comparison Detail")
    st.write(
        "Revenue capture with 95% confidence intervals — models whose intervals overlap "
        "substantially should be considered statistically tied, not ranked as strictly better/worse."
    )

    fig2 = go.Figure()
    lb_sorted = lb.sort_values(capture_col, ascending=True)
    ci_low_col = [c for c in lb.columns if "ci_95_low" in c][0]
    ci_high_col = [c for c in lb.columns if "ci_95_high" in c][0]
    fig2.add_trace(go.Bar(
        y=lb_sorted["model"], x=lb_sorted[capture_col], orientation="h",
        error_x=dict(
            type="data", symmetric=False,
            array=lb_sorted[ci_high_col] - lb_sorted[capture_col],
            arrayminus=lb_sorted[capture_col] - lb_sorted[ci_low_col],
        ),
        marker_color="#2F5496",
    ))
    fig2.add_vline(x=top_pct, line_dash="dash", line_color="red",
                    annotation_text="Random targeting baseline")
    fig2.update_layout(
        title=f"Revenue Capture at Top {int(top_pct*100)}% Targeting (with 95% CI)",
        xaxis_title="Fraction of Total Revenue Captured", height=350,
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.info(
        "**Why the honest comparison matters:** if two models' confidence intervals overlap, "
        "the 'better' one in this table might just be noise. This dashboard shows you both the "
        "ranking AND the uncertainty around it — most vendor demos show only the first."
    )

    st.divider()
    st.caption(
        "Methodology: models are trained on each customer's purchase history through a cutoff "
        "date, then evaluated against their ACTUAL spend in a later, held-out period they were "
        "never trained on — see docs/ in the repository for full methodology."
    )


if __name__ == "__main__":
    main()
