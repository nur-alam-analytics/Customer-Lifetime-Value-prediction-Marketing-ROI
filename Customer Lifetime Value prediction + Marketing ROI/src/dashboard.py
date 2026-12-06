"""
Streamlit dashboard for the Customer Lifetime Value benchmark.
The dashboard presents historical holdout model comparisons, not
incremental marketing ROI or causal campaign outcomes.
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

    st.title("Customer Lifetime Value Benchmark")
    st.caption(
        "Which model best ranks customers by future spend? "
        "Compared on a historical, customer-level holdout—not a live campaign experiment."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers Analyzed", f"{summary['n_customers']:,}")
    col2.metric(
        "Repeat Purchasers",
        f"{summary['n_customers_returned']:,}",
        f"{summary['n_customers_returned']/summary['n_customers']*100:.1f}% of customers",
    )
    col3.metric("Revenue in Holdout Window", f"${summary['total_holdout_revenue']:,.0f}")
    col4.metric("Highest Observed Capture", summary["winner"])

    st.divider()

    st.subheader("Observed Revenue Capture Advantage")
    st.write(
        "Choose the share of customers ranked for review. The figures show what fraction "
        "of historical holdout revenue came from that ranked group, compared with the "
        "same-sized random-selection reference."
    )
    top_pct = st.select_slider(
        "Share of customers selected by predicted value",
        options=[0.1, 0.2, 0.3],
        value=0.2,
        format_func=lambda x: f"{int(x*100)}%",
    )

    lb = leaderboards[top_pct].copy()
    capture_col = [c for c in lb.columns if "revenue_capture" in c][0]
    ci_low_col = [c for c in lb.columns if "ci_95_low" in c][0]
    ci_high_col = [c for c in lb.columns if "ci_95_high" in c][0]
    lb["capture_advantage_pp"] = (lb[capture_col] - top_pct) * 100
    lb_display = lb.sort_values("capture_advantage_pp", ascending=False)
    best_row = lb_display.iloc[0]

    st.info(
        f"**Highest observed capture in this benchmark: {best_row['model']}.** "
        f"Its top {int(top_pct*100)}% ranked customer group accounted for "
        f"**{best_row[capture_col]*100:.1f}%** of historical holdout revenue, "
        f"**{best_row['capture_advantage_pp']:.1f} percentage points** above the "
        f"{int(top_pct*100)}% random-selection reference. This is a descriptive "
        "holdout comparison, not proof that this model is statistically or "
        "commercially superior to the alternatives."
    )

    fig = px.bar(
        lb_display,
        x="model",
        y="capture_advantage_pp",
        title=f"Observed Holdout Revenue-Capture Advantage (Top {int(top_pct*100)}%)",
        labels={
            "capture_advantage_pp": "Percentage points above random reference",
            "model": "Model",
        },
    )
    st.plotly_chart(fig, use_container_width=True)

    st.warning(
        "**This is not marketing ROI or incremental revenue.** A revenue-capture share "
        "cannot be multiplied by a marketing budget to estimate added dollars. The analysis "
        "does not observe campaign treatment, contact costs, contribution margin, or a "
        "control-group outcome. A controlled campaign experiment is needed to estimate "
        "incremental commercial impact."
    )

    st.divider()
    st.subheader("Model Comparison Detail")
    fig2 = go.Figure()
    lb_sorted = lb.sort_values(capture_col, ascending=True)
    fig2.add_trace(
        go.Bar(
            y=lb_sorted["model"],
            x=lb_sorted[capture_col],
            orientation="h",
            error_x=dict(
                type="data",
                symmetric=False,
                array=lb_sorted[ci_high_col] - lb_sorted[capture_col],
                arrayminus=lb_sorted[capture_col] - lb_sorted[ci_low_col],
            ),
        )
    )
    fig2.add_vline(
        x=top_pct,
        line_dash="dash",
        annotation_text="Random-selection reference",
    )
    fig2.update_layout(
        title=(
            f"Share of Holdout Revenue from Top {int(top_pct*100)}% "
            "(Customer Bootstrap 95% CI)"
        ),
        xaxis_title="Fraction of total holdout revenue",
        height=350,
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.info(
        "Intervals shown are customer-bootstrap intervals for each model's capture share. "
        "They are not paired intervals for differences between models. Overlap or "
        "non-overlap should not be used alone to declare models equivalent or different."
    )
    st.caption(
        "Dataset: CDNOW historical transactions (1997–1998). The holdout results describe "
        "this dataset and period; they do not establish performance on a current business."
    )


if __name__ == "__main__":
    main()
