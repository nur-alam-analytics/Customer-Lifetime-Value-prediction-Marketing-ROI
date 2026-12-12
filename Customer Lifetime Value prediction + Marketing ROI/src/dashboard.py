"""
Streamlit dashboard for the Customer Lifetime Value benchmark.
The dashboard presents historical holdout model comparisons, not
incremental marketing ROI or causal campaign outcomes.
"""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results"

st.set_page_config(page_title="Customer LTV Benchmark", layout="wide", page_icon="📈")


@st.cache_data
def load_results():
    with open(RESULTS_DIR / "training_summary.json") as f:
        summary = json.load(f)
    leaderboard_20 = pd.read_csv(RESULTS_DIR / "leaderboard_top20.csv")
    leaderboard_10 = pd.read_csv(RESULTS_DIR / "leaderboard_top10.csv")
    leaderboard_30 = pd.read_csv(RESULTS_DIR / "leaderboard_top30.csv")
    customer_path = RESULTS_DIR / "customer_level_holdout_predictions.csv"
    customers = pd.read_csv(customer_path) if customer_path.exists() else None
    return summary, {0.1: leaderboard_10, 0.2: leaderboard_20, 0.3: leaderboard_30}, customers


def main():
    summary, leaderboards, customers = load_results()

    st.title("Customer Lifetime Value Benchmark")
    st.caption(
        "Which model best ranks customers by future spend? "
        "Compared on a historical, customer-level holdout—not a live campaign experiment."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers Analyzed", f"{summary['n_customers']:,}")
    col2.metric(
        "Customers Who Returned",
        f"{summary['n_customers_returned']:,}",
        f"{summary['n_customers_returned']/summary['n_customers']*100:.1f}% of customers",
    )
    col3.metric("Revenue in Holdout Window", f"${summary['total_holdout_revenue']:,.0f}")
    col4.metric("Models Compared", str(len(summary["leaderboard"])))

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

    st.divider()
    st.subheader("Customer Segment View")
    st.write(
        "The held-out customers are grouped using purchase history available at the "
        "calibration cutoff. Repeat buyers are split at the median inactivity period. "
        "These are descriptive review groups, not proven churn labels or campaign audiences."
    )

    if customers is None:
        st.info(
            "Customer-level results are not present yet. Run python -m src.train "
            "to generate the out-of-sample customer file and refresh this dashboard."
        )
    else:
        required = {
            "frequency", "recency", "T", "actual_holdout_spend",
            f"predicted_{best_row['model']}",
        }
        missing = required.difference(customers.columns)
        if missing:
            st.warning(
                "The customer-level results file is missing required fields: "
                + ", ".join(sorted(missing))
                + ". Re-run the training pipeline to regenerate it."
            )
        else:
            view = customers.copy()
            view["inactive_days_at_cutoff"] = (view["T"] - view["recency"]).clip(lower=0)
            repeat_mask = view["frequency"] > 0
            # Use a fixed threshold calculated from the full calibration
            # population, not a threshold tuned to the held-out test cohort.
            inactivity_median = summary.get("repeat_buyer_inactivity_median_days")
            if inactivity_median is None:
                inactivity_median = (
                    view.loc[repeat_mask, "inactive_days_at_cutoff"].median()
                    if repeat_mask.any()
                    else 0
                )

            view["segment"] = "One-time / no repeat purchase"
            view.loc[
                repeat_mask & (view["inactive_days_at_cutoff"] <= inactivity_median),
                "segment",
            ] = "More recently active repeat buyer"
            view.loc[
                repeat_mask & (view["inactive_days_at_cutoff"] > inactivity_median),
                "segment",
            ] = "Longer-inactive repeat buyer"

            prediction_col = f"predicted_{best_row['model']}"
            segment_summary = (
                view.groupby("segment", observed=True)
                .agg(
                    customers=("actual_holdout_spend", "size"),
                    repeat_rate=("actual_holdout_spend", lambda x: (x > 0).mean()),
                    mean_predicted_spend=(prediction_col, "mean"),
                    mean_observed_spend=("actual_holdout_spend", "mean"),
                )
                .reset_index()
            )
            segment_summary["repeat_rate"] = segment_summary["repeat_rate"] * 100
            st.caption(
                f"Repeat-buyer split: median inactivity of {inactivity_median:.0f} days "
                "among repeat buyers in the full calibration population."
            )
            st.dataframe(
                segment_summary.rename(
                    columns={
                        "segment": "Calibration-period segment",
                        "customers": "Customers",
                        "repeat_rate": "Holdout repeat rate (%)",
                        "mean_predicted_spend": "Mean predicted holdout spend ($)",
                        "mean_observed_spend": "Mean observed holdout spend ($)",
                    }
                ).round(2),
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Predicted vs. Observed Spend by Prediction Decile")
            view["prediction_decile"] = pd.qcut(
                view[prediction_col].rank(method="first"),
                q=10,
                labels=False,
                duplicates="drop",
            ) + 1
            decile_summary = (
                view.groupby("prediction_decile", observed=True)
                .agg(
                    mean_predicted=(prediction_col, "mean"),
                    mean_observed=("actual_holdout_spend", "mean"),
                    customers=("actual_holdout_spend", "size"),
                )
                .reset_index()
            )
            decile_long = decile_summary.melt(
                id_vars=["prediction_decile", "customers"],
                value_vars=["mean_predicted", "mean_observed"],
                var_name="measure",
                value_name="mean_spend",
            )
            decile_long["measure"] = decile_long["measure"].map(
                {
                    "mean_predicted": "Mean predicted spend",
                    "mean_observed": "Mean observed spend",
                }
            )
            fig3 = px.line(
                decile_long,
                x="prediction_decile",
                y="mean_spend",
                color="measure",
                markers=True,
                hover_data=["customers"],
                title="Mean predicted and observed holdout spend by customer decile",
                labels={
                    "prediction_decile": "Predicted-value decile (1 = lowest)",
                    "mean_spend": "Mean holdout spend ($)",
                    "measure": "Measure",
                },
            )
            st.plotly_chart(fig3, use_container_width=True)
            st.caption(
                "Deciles are formed from the selected model's out-of-sample predictions. "
                "Observed spend is shown for the same held-out customers. Differences "
                "describe calibration in this historical sample, not future performance."
            )

    # Additional reproducible diagnostics generated from the saved out-of-sample
    # customer predictions by running the segment_diagnostics module.
    segment_path = RESULTS_DIR / "frequency_segment_diagnostics.csv"
    capacity_path = RESULTS_DIR / "xgboost_capacity_curve.csv"
    overlap_path = RESULTS_DIR / "top20_audience_overlap.json"

    if segment_path.exists() and capacity_path.exists() and overlap_path.exists():
        st.divider()
        st.subheader("Repeat-Frequency Diagnostics")
        st.write(
            "These groups are based only on repeat purchases observed before the "
            "calibration cutoff. The return rates and revenue shares are measured "
            "in the later held-out test sample."
        )
        frequency = pd.read_csv(segment_path)
        frequency["return_rate_pct"] = frequency["holdout_return_rate"] * 100
        frequency["ci_low_pct"] = frequency["return_rate_ci95_low"] * 100
        frequency["ci_high_pct"] = frequency["return_rate_ci95_high"] * 100
        fig4 = px.bar(
            frequency,
            x="calibration_frequency_segment",
            y="return_rate_pct",
            error_y=frequency["ci_high_pct"] - frequency["return_rate_pct"],
            error_y_minus=frequency["return_rate_pct"] - frequency["ci_low_pct"],
            title="Holdout return rate by calibration-period repeat frequency",
            labels={
                "calibration_frequency_segment": "Prior repeat purchases",
                "return_rate_pct": "Customers who returned (%)",
            },
        )
        st.plotly_chart(fig4, use_container_width=True)
        fig5 = px.bar(
            frequency,
            x="calibration_frequency_segment",
            y="holdout_revenue_share",
            title="Share of holdout revenue by prior repeat frequency",
            labels={
                "calibration_frequency_segment": "Prior repeat purchases",
                "holdout_revenue_share": "Share of holdout revenue",
            },
        )
        fig5.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig5, use_container_width=True)

        bias_view = frequency[
            [
                "calibration_frequency_segment",
                "customers",
                "actual_holdout_revenue",
                "xgboost_predicted_total",
                "xgboost_bias_pct_of_actual",
            ]
        ].copy()
        bias_view["xgboost_bias_pct_of_actual"] *= 100
        st.caption(
            "Segment-level aggregate calibration: positive bias means predicted "
            "spend exceeded observed spend; negative bias means it fell short."
        )
        st.dataframe(
            bias_view.rename(
                columns={
                    "calibration_frequency_segment": "Calibration segment",
                    "customers": "Customers",
                    "actual_holdout_revenue": "Observed holdout spend ($)",
                    "xgboost_predicted_total": "XGBoost predicted spend ($)",
                    "xgboost_bias_pct_of_actual": "Aggregate bias (%)",
                }
            ).round(2),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Targeting Capacity")
        capacity = pd.read_csv(capacity_path)
        fig6 = px.line(
            capacity,
            x="targeted_customer_share",
            y="holdout_revenue_capture_rate",
            markers=True,
            title="Observed holdout revenue captured as the selected audience expands",
            labels={
                "targeted_customer_share": "Share of customers selected",
                "holdout_revenue_capture_rate": "Share of holdout revenue captured",
            },
        )
        fig6.update_xaxes(tickformat=".0%")
        fig6.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig6, use_container_width=True)

        with open(overlap_path) as f:
            overlap = json.load(f)
        m1, m2, m3 = st.columns(3)
        m1.metric("Top-20 audience overlap", f"{overlap['share_of_each_audience_shared']*100:.1f}%")
        m2.metric("Shared customers", f"{overlap['shared_customers']:,}")
        m3.metric("Different selections per method", f"{overlap['customers_selected_by_only_one_method']:,}")
        st.caption(
            "Audience overlap compares XGBoost with the simple heuristic. It is "
            "descriptive and does not show which substitutions would create incremental lift."
        )
    else:
        st.info(
            "Additional segment and capacity diagnostics are available after running "
            "the segment_diagnostics module from the project root."
        )

    # Forward-chaining temporal backtest. This is a separate calendar-period
    # evaluation and must not be blended into the original random-customer split.
    temporal_metrics_path = RESULTS_DIR / "temporal_backtest_metrics.csv"
    temporal_summary_path = RESULTS_DIR / "temporal_backtest_summary.json"
    if temporal_metrics_path.exists() and temporal_summary_path.exists():
        st.divider()
        st.subheader("Forward-Chaining Temporal Backtest")
        with open(temporal_summary_path) as f:
            temporal_summary = json.load(f)
        st.write(
            f"Separate {temporal_summary['horizon_days']}-day evaluation: models are "
            f"trained on earlier customer snapshots and evaluated on the later period "
            f"from {temporal_summary['test_cutoff']} to {temporal_summary['test_end']}. "
            "These results are not pooled with the original 39-week customer holdout."
        )
        temporal_metrics = pd.read_csv(temporal_metrics_path)
        temporal_capture = "top20pct_revenue_capture"
        temporal_low = "top20pct_ci95_low"
        temporal_high = "top20pct_ci95_high"
        if {temporal_capture, temporal_low, temporal_high}.issubset(temporal_metrics.columns):
            temporal_metrics = temporal_metrics.sort_values(temporal_capture, ascending=False)
            st.dataframe(
                temporal_metrics[
                    ["model", "customers", "mae", "rmse", "spearman_corr",
                     temporal_capture, temporal_low, temporal_high]
                ].rename(
                    columns={
                        "model": "Model",
                        "customers": "Test customers",
                        "mae": "MAE ($)",
                        "rmse": "RMSE ($)",
                        "spearman_corr": "Spearman correlation",
                        temporal_capture: "Top-20% revenue capture",
                        temporal_low: "95% CI lower",
                        temporal_high: "95% CI upper",
                    }
                ).round(3),
                use_container_width=True,
                hide_index=True,
            )
            fig7 = px.bar(
                temporal_metrics,
                x="model",
                y=temporal_capture,
                title="Top-20% observed revenue capture in the later temporal test",
                labels={
                    "model": "Model",
                    temporal_capture: "Share of test-period revenue captured",
                },
            )
            fig7.add_hline(y=0.20, line_dash="dash", annotation_text="20% random reference")
            st.plotly_chart(fig7, use_container_width=True)

        comparisons_path = RESULTS_DIR / "temporal_backtest_comparisons.csv"
        frequency_path = RESULTS_DIR / "temporal_frequency_segments.csv"
        if comparisons_path.exists():
            st.subheader("Paired Top-20% Model Comparisons")
            paired = pd.read_csv(comparisons_path)
            st.caption(
                "Positive differences favour BG/NBD + Gamma-Gamma. The paired "
                "bootstrap uses the same resampled test customers for both models."
            )
            st.dataframe(
                paired.rename(
                    columns={
                        "reference_model": "Reference model",
                        "comparison_model": "Compared model",
                        "capture_difference_pp": "Capture difference (pp)",
                        "ci95_low_pp": "95% CI lower (pp)",
                        "ci95_high_pp": "95% CI upper (pp)",
                        "ci_excludes_zero": "Interval excludes zero",
                    }
                ).round(3),
                use_container_width=True,
                hide_index=True,
            )
        if frequency_path.exists():
            st.subheader("Later-Period Return Behaviour by Prior Frequency")
            temporal_frequency = pd.read_csv(frequency_path)
            temporal_frequency["return_rate_pct"] = temporal_frequency["holdout_return_rate"] * 100
            temporal_frequency["ci_low_pct"] = temporal_frequency["return_rate_ci95_low"] * 100
            temporal_frequency["ci_high_pct"] = temporal_frequency["return_rate_ci95_high"] * 100
            st.dataframe(
                temporal_frequency[
                    [
                        "calibration_frequency_segment",
                        "customers",
                        "customer_share",
                        "return_rate_pct",
                        "ci_low_pct",
                        "ci_high_pct",
                        "holdout_revenue_share",
                    ]
                ].rename(
                    columns={
                        "calibration_frequency_segment": "Prior repeat purchases",
                        "customers": "Customers",
                        "customer_share": "Share of test base",
                        "return_rate_pct": "Holdout return rate (%)",
                        "ci_low_pct": "95% CI lower (%)",
                        "ci_high_pct": "95% CI upper (%)",
                        "holdout_revenue_share": "Share of holdout revenue",
                    }
                ).round(3),
                use_container_width=True,
                hide_index=True,
            )
        st.caption(
            "This later-period test is a stronger check on calendar-time transfer, "
            "but it is still based on one short historical test window. It is not a "
            "modern Shopify benchmark, causal lift estimate or campaign ROI result."
        )
    else:
        st.info(
            "The separate temporal backtest is available after running "
            "python -m src.temporal_backtest from the project root."
        )

    st.caption(
        "Dataset: CDNOW historical transactions (1997–1998). The holdout results describe "
        "this dataset and period; they do not establish performance on a current business."
    )


if __name__ == "__main__":
    main()
