"""Portfolio Overview dashboard view."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from acturisk.actuarial.metrics import summarize_portfolio
from acturisk.actuarial.segmentation import segment_portfolio
from acturisk.config import THEME_PALETTE
from acturisk.ui.components import (
    format_inr,
    format_pct,
    render_chart,
    render_kpi_row,
    render_metric_explanations,
    render_page_header,
    render_section_heading,
)
from acturisk.ui.theme import CHART_COLOR_SEQUENCE


def render(df: pd.DataFrame) -> None:
    """Render the Portfolio Overview module."""
    render_page_header(
        "Portfolio Overview",
        "Executive summary of exposure, earned premiums, incurred claims, and observed actuarial KPIs.",
    )

    if df.empty:
        st.warning("No policies match the current sidebar filters. Adjust filters to view portfolio metrics.")
        return

    summary = summarize_portfolio(df)

    lr_accent = "positive" if summary.loss_ratio <= 0.75 else ("warning" if summary.loss_ratio <= 0.90 else "negative")
    cards = [
        {
            "label": "Total Policies",
            "value": f"{summary.policy_count:,}",
            "subtext": f"{summary.claiming_policy_count:,} claiming ({format_pct(summary.claim_incidence_rate, 1)})",
            "accent": "primary",
        },
        {
            "label": "Total Exposure",
            "value": f"{summary.total_exposure:,.2f}",
            "subtext": "Earned policy-years",
            "accent": "primary",
        },
        {
            "label": "Total Earned Premium",
            "value": format_inr(summary.total_earned_premium, 0),
            "subtext": f"Avg {format_inr(summary.average_premium, 0)} / exp-yr",
            "accent": "primary",
        },
        {
            "label": "Total Incurred Claim Amount",
            "value": format_inr(summary.total_incurred_claims, 0),
            "subtext": f"Total Claims: {summary.total_claim_count:,}",
            "accent": "primary",
        },
        {
            "label": "Claim Frequency",
            "value": f"{summary.claim_frequency:.4f}",
            "subtext": "Total Claims / Exposure-Year",
            "accent": "primary",
        },
        {
            "label": "Average Claim Severity",
            "value": format_inr(summary.claim_severity, 0),
            "subtext": "Incurred Amount / Total Claims (₹)",
            "accent": "primary",
        },
        {
            "label": "Pure Premium",
            "value": format_inr(summary.pure_premium, 0),
            "subtext": "Incurred Amount / Exposure-Year (₹)",
            "accent": "primary",
        },
        {
            "label": "Loss Ratio",
            "value": format_pct(summary.loss_ratio, 2),
            "subtext": "Incurred Amount / Earned Premium (%)",
            "accent": lr_accent,
        },
    ]
    render_kpi_row(cards, columns_per_row=4)

    render_metric_explanations(
        {
            "Claim Frequency": "Total Claims / Total Exposure (claims per policy-year).",
            "Claim Severity": "Total Incurred Claim Amount / Total Claims (₹ per claim).",
            "Pure Premium": "Total Incurred Claim Amount / Total Exposure (₹ per policy-year; equals Frequency × Severity).",
            "Loss Ratio": "Total Incurred Claim Amount / Total Earned Premium (%).",
            "Average Premium": "Total Earned Premium / Total Exposure (₹ per policy-year).",
        }
    )

    by_type = segment_portfolio(df, "policy_type").sort_values(
        "total_earned_premium", ascending=False
    )
    by_region = segment_portfolio(df, "region").sort_values(
        "loss_ratio", ascending=True
    )

    render_section_heading(
        "Portfolio Composition & Underwriting Performance",
        "Comparison of earned premium, incurred claims, line-of-business mix, and regional loss experience.",
    )

    col_left, col_right = st.columns(2)

    with col_left:
        fig_pvc = go.Figure(
            data=[
                go.Bar(
                    name="Earned Premium",
                    x=by_type["policy_type"],
                    y=by_type["total_earned_premium"],
                    marker_color=CHART_COLOR_SEQUENCE[0],
                    hovertemplate="%{x}<br>Earned Premium: ₹%{y:,.0f}<extra></extra>",
                ),
                go.Bar(
                    name="Incurred Claim Amount",
                    x=by_type["policy_type"],
                    y=by_type["total_incurred_claims"],
                    marker_color=CHART_COLOR_SEQUENCE[1],
                    hovertemplate="%{x}<br>Incurred Claim Amount: ₹%{y:,.0f}<extra></extra>",
                ),
            ]
        )
        fig_pvc.update_layout(barmode="group", yaxis_title="Amount (₹)")
        render_chart(fig_pvc, title="Earned Premium vs. Incurred Claim Amount by Policy Type", key="ov_pvc")

    with col_right:
        fig_mix = go.Figure(
            data=[
                go.Pie(
                    labels=by_type["policy_type"],
                    values=by_type["total_exposure"],
                    hole=0.52,
                    marker={"colors": list(CHART_COLOR_SEQUENCE[: len(by_type)])},
                    textinfo="label+percent",
                    hovertemplate="%{label}<br>Exposure: %{value:,.1f} yrs (%{percent})<extra></extra>",
                )
            ]
        )
        render_chart(fig_mix, title="Policy-Type Distribution (by Earned Exposure)", key="ov_mix")

    col_bot_left, col_bot_right = st.columns(2)

    with col_bot_left:
        max_lr_pct = float(by_region["loss_ratio"].max() * 100.0)
        fig_reg_lr = go.Figure(
            data=[
                go.Bar(
                    x=by_region["loss_ratio"] * 100.0,
                    y=by_region["region"],
                    orientation="h",
                    marker_color=CHART_COLOR_SEQUENCE[0],
                    text=[f"{v * 100:.1f}%" for v in by_region["loss_ratio"]],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{y}<br>Loss Ratio: %{x:.2f}%<extra></extra>",
                )
            ]
        )
        fig_reg_lr.add_vline(
            x=100.0,
            line_dash="dash",
            line_color=THEME_PALETTE["warning"],
            annotation_text="100% Breakeven",
            annotation_position="top left",
            annotation_font_color=THEME_PALETTE["warning"],
            annotation_yshift=4,
        )
        fig_reg_lr.update_layout(
            xaxis_title="Loss Ratio (%)",
            xaxis_range=[0, max(122.0, max_lr_pct * 1.20)],
        )
        render_chart(fig_reg_lr, title="Regional Loss Ratio (%)", key="ov_reg_lr")

    with col_bot_right:
        claiming = df[df["claim_count"] > 0]
        if claiming.empty:
            st.info("No claiming policies in the current filtered selection.")
        else:
            scale_mode = st.radio(
                "Claims Distribution Scale",
                options=["Log10 Scale (All Claims)", "Linear Scale (95th Pct Zoom)"],
                horizontal=True,
                key="ov_claims_scale",
            )
            amounts = claiming["incurred_claim_amount"].to_numpy(dtype=float)
            if scale_mode == "Log10 Scale (All Claims)":
                log_vals = np.log10(np.clip(amounts, 1.0, None))
                fig_dist = go.Figure(
                    data=[
                        go.Histogram(
                            x=log_vals,
                            nbinsx=30,
                            marker_color=CHART_COLOR_SEQUENCE[1],
                            hovertemplate="Log10(₹): %{x:.2f}<br>Policies: %{y}<extra></extra>",
                        )
                    ]
                )
                fig_dist.update_layout(
                    xaxis_title="Incurred Claim Amount (₹, Log10 Transformed Axis)",
                    yaxis_title="Claiming Policy Count",
                    xaxis={
                        "tickvals": [3, 3.5, 4, 4.5, 5, 5.5, 6],
                        "ticktext": ["₹1k", "₹3.2k", "₹10k", "₹31.6k", "₹100k", "₹316k", "₹1M"],
                    },
                )
                render_chart(
                    fig_dist,
                    title="Incurred Claim Amount Distribution (Log10 Scale, All Claims)",
                    caption=f"All {len(claiming):,} claiming policies retained (range: {format_inr(float(amounts.min()), 0)} to {format_inr(float(amounts.max()), 0)}).",
                    key="ov_claims_dist",
                )
            else:
                p95 = float(np.percentile(amounts, 95))
                tail_count = int((amounts > p95).sum())
                fig_dist = go.Figure(
                    data=[
                        go.Histogram(
                            x=amounts,
                            nbinsx=60,
                            marker_color=CHART_COLOR_SEQUENCE[1],
                            hovertemplate="Claim Range: ₹%{x:,.0f}<br>Policies: %{y}<extra></extra>",
                        )
                    ]
                )
                fig_dist.update_layout(
                    xaxis_title="Incurred Claim Amount per Claiming Policy (₹, Zoomed ≤ 95th Pct)",
                    yaxis_title="Claiming Policy Count",
                    xaxis_range=[0, p95 * 1.05],
                )
                render_chart(
                    fig_dist,
                    title="Incurred Claim Amount Distribution (Zoomed ≤ 95th Percentile)",
                    caption=f"All {len(claiming):,} claiming policies retained; viewport zoomed to 95th percentile ({format_inr(p95, 0)}). {tail_count:,} large tail claims up to {format_inr(float(amounts.max()), 0)} remain in the dataset.",
                    key="ov_claims_dist",
                )
