"""Claims Analysis dashboard view."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from acturisk.actuarial.metrics import summarize_portfolio
from acturisk.actuarial.segmentation import segment_portfolio
from acturisk.ui.components import (
    format_inr,
    format_pct,
    render_chart,
    render_data_table,
    render_kpi_row,
    render_page_header,
    render_section_heading,
)
from acturisk.ui.theme import CHART_COLOR_SEQUENCE


def render(df: pd.DataFrame) -> None:
    """Render the Claims Analysis module."""
    render_page_header(
        "Claims Analysis",
        "Detailed breakdown of claim frequency, severity distributions, and zero-claim vs. claiming policy behaviour.",
    )

    if df.empty:
        st.warning("No policies match the current sidebar filters. Adjust filters to view claims analysis.")
        return

    summary = summarize_portfolio(df)
    cards = [
        {
            "label": "Claim Frequency",
            "value": f"{summary.claim_frequency:.4f}",
            "subtext": f"{summary.total_claim_count:,} claims / {summary.total_exposure:,.1f} exp-yrs",
            "accent": "primary",
        },
        {
            "label": "Average Claim Severity",
            "value": format_inr(summary.claim_severity, 0),
            "subtext": "Mean cost per incurred claim",
            "accent": "primary",
        },
        {
            "label": "Claiming Policies",
            "value": f"{summary.claiming_policy_count:,}",
            "subtext": f"{format_pct(summary.claim_incidence_rate, 2)} of portfolio",
            "accent": "primary",
        },
        {
            "label": "Total Incurred Claim Amount",
            "value": format_inr(summary.total_incurred_claims, 0),
            "subtext": f"Total Claims: {summary.total_claim_count:,} | Pure Prem: {format_inr(summary.pure_premium, 0)} / exp-yr",
            "accent": "primary",
        },
    ]
    render_kpi_row(cards, columns_per_row=4)

    by_type = segment_portfolio(df, "policy_type").sort_values("total_incurred_claims", ascending=False)
    by_region = segment_portfolio(df, "region").sort_values("total_incurred_claims", ascending=False)

    render_section_heading(
        "Claims Experience by Policy Type & Region",
        "Charts update dynamically with sidebar policy-type, region, and age-band filters.",
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_type = go.Figure(
            data=[
                go.Bar(
                    name="Incurred Claim Amount (₹)",
                    x=by_type["policy_type"],
                    y=by_type["total_incurred_claims"],
                    marker_color=CHART_COLOR_SEQUENCE[0],
                    hovertemplate="%{x}<br>Incurred Amount: ₹%{y:,.0f}<extra></extra>",
                )
            ]
        )
        fig_type.update_layout(yaxis_title="Total Incurred Claim Amount (₹)")
        render_chart(fig_type, title="Total Incurred Claim Amount by Policy Type", key="ca_by_type")

    with c2:
        fig_reg = go.Figure(
            data=[
                go.Bar(
                    name="Claim Frequency",
                    x=by_region["region"],
                    y=by_region["claim_frequency"],
                    marker_color=CHART_COLOR_SEQUENCE[1],
                    hovertemplate="%{x}<br>Frequency: %{y:.4f}<extra></extra>",
                )
            ]
        )
        fig_reg.update_layout(yaxis_title="Claim Frequency (claims / exp-yr)")
        render_chart(fig_reg, title="Claim Frequency by Region", key="ca_by_region")

    render_section_heading(
        "Severity & Claim Count Distributions",
        "Right-skewed Gamma severity behaviour on claiming policies alongside portfolio claim-count frequencies.",
    )

    c3, c4 = st.columns(2)
    with c3:
        claiming = df[df["claim_count"] > 0]
        if claiming.empty:
            st.info("No claiming policies in the current filtered selection.")
        else:
            use_log_y = st.checkbox(
                "Use Log10 Y-Axis (All Claims Retained)",
                value=True,
                key="ca_sev_log_y",
            )
            fig_sev = go.Figure(
                data=[
                    go.Box(
                        x=claiming["policy_type"],
                        y=claiming["incurred_claim_amount"],
                        marker_color=CHART_COLOR_SEQUENCE[0],
                        boxmean=True,
                    )
                ]
            )
            fig_sev.update_layout(
                yaxis_title="Incurred Claim Amount (₹, Log Scale)" if use_log_y else "Incurred Claim Amount (₹)",
                xaxis_title="Policy Type",
                yaxis_type="log" if use_log_y else "linear",
            )
            render_chart(fig_sev, title="Incurred Claim Amount Distribution by Policy Type", key="ca_sev_box")

    with c4:
        count_dist = (
            df["claim_count"]
            .value_counts()
            .sort_index()
            .rename_axis("claim_count")
            .reset_index(name="policy_count")
        )
        fig_cnt = go.Figure(
            data=[
                go.Bar(
                    x=count_dist["claim_count"].astype(str),
                    y=count_dist["policy_count"],
                    marker_color=CHART_COLOR_SEQUENCE[2],
                    text=count_dist["policy_count"],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="Claims: %{x}<br>Policies: %{y:,}<extra></extra>",
                )
            ]
        )
        fig_cnt.update_layout(
            xaxis_title="Number of Claims per Policy",
            yaxis_title="Policy Count",
            yaxis_range=[0, float(count_dist["policy_count"].max()) * 1.15],
        )
        render_chart(fig_cnt, title="Claim Count Distribution", key="ca_cnt_dist")

    render_section_heading(
        "Zero-Claim vs. Claiming Policies",
        "Comparison of portfolio share, earned exposure, and earned premium across non-claiming and claiming cohorts.",
    )

    zero_mask = df["claim_count"] == 0
    cohort_rows = []
    for label, sub in [("Zero-Claim Policies (0 claims)", df[zero_mask]), ("Claiming Policies (1+ claims)", df[~zero_mask])]:
        cohort_rows.append(
            {
                "Cohort": label,
                "Policies": len(sub),
                "Policy Share": format_pct(len(sub) / len(df), 2),
                "Total Exposure": round(float(sub["exposure"].sum()), 2),
                "Total Earned Premium (₹)": round(float(sub["earned_premium"].sum()), 2),
                "Total Claims": int(sub["claim_count"].sum()),
                "Total Incurred Claim Amount (₹)": round(float(sub["incurred_claim_amount"].sum()), 2),
            }
        )
    render_data_table(pd.DataFrame(cohort_rows), key="ca_cohort_table")
