"""Risk Analysis & Relativity Segmentation dashboard view."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from acturisk.actuarial.segmentation import segment_portfolio
from acturisk.config import THEME_PALETTE
from acturisk.ui.components import (
    render_chart,
    render_data_table,
    render_disclaimer_banner,
    render_page_header,
    render_section_heading,
)
from acturisk.ui.theme import CHART_COLOR_SEQUENCE


def _plot_relativity_chart(seg_df: pd.DataFrame, dim_col: str, title: str, key: str) -> None:
    """Plot frequency, severity, pure-premium, and loss-ratio relativities vs 1.00x."""
    fig = go.Figure(
        data=[
            go.Bar(
                name="Frequency Relativity",
                x=seg_df[dim_col],
                y=seg_df["frequency_relativity"],
                marker_color=CHART_COLOR_SEQUENCE[0],
            ),
            go.Bar(
                name="Severity Relativity",
                x=seg_df[dim_col],
                y=seg_df["severity_relativity"],
                marker_color=CHART_COLOR_SEQUENCE[1],
            ),
            go.Bar(
                name="Pure Premium Relativity",
                x=seg_df[dim_col],
                y=seg_df["pure_premium_relativity"],
                marker_color=CHART_COLOR_SEQUENCE[3],
            ),
            go.Bar(
                name="Loss Ratio Relativity",
                x=seg_df[dim_col],
                y=seg_df["loss_ratio_relativity"],
                marker_color=CHART_COLOR_SEQUENCE[4],
            ),
        ]
    )
    fig.add_hline(
        y=1.0,
        line_dash="dash",
        line_color=THEME_PALETTE["text_secondary"],
        annotation_text="1.00x Portfolio Baseline",
    )
    fig.update_layout(barmode="group", yaxis_title="Relativity vs. Portfolio (1.00 = Average)")
    render_chart(fig, title=title, key=key)


def _format_segment_table(seg_df: pd.DataFrame, dim_col: str) -> pd.DataFrame:
    """Format segmentation table for clean display."""
    display = seg_df[
        [
            dim_col,
            "policy_count",
            "total_exposure",
            "claim_frequency",
            "claim_severity",
            "pure_premium",
            "loss_ratio",
            "frequency_relativity",
            "severity_relativity",
            "pure_premium_relativity",
            "loss_ratio_relativity",
        ]
    ].copy()
    display.columns = [
        dim_col.replace("_", " ").title(),
        "Policies",
        "Exposure",
        "Frequency",
        "Severity (₹)",
        "Pure Prem (₹)",
        "Loss Ratio",
        "Freq Rel",
        "Sev Rel",
        "PP Rel",
        "LR Rel",
    ]
    display["Exposure"] = display["Exposure"].round(2)
    display["Frequency"] = display["Frequency"].round(4)
    display["Severity (₹)"] = display["Severity (₹)"].round(0)
    display["Pure Prem (₹)"] = display["Pure Prem (₹)"].round(0)
    display["Loss Ratio"] = (display["Loss Ratio"] * 100.0).round(2)
    for col in ("Freq Rel", "Sev Rel", "PP Rel", "LR Rel"):
        display[col] = display[col].round(3)
    return display


def render(df: pd.DataFrame) -> None:
    """Render the Risk Analysis module."""
    render_page_header(
        "Risk Analysis",
        "One-way actuarial risk segmentation and relativities across Indian regions, policy types, and age bands.",
    )

    render_disclaimer_banner(
        "Observed historical relativities are descriptive one-way experience ratios "
        "relative to the filtered portfolio average. They do not control for confounding "
        "factors and are not automatically approved pricing factors.",
        title="Analytical Note",
    )

    if df.empty:
        st.warning("No policies match the current sidebar filters. Adjust filters to view risk segmentation.")
        return

    tab_region, tab_type, tab_age = st.tabs(
        ["Regional Risk", "Policy-Type Risk", "Age-Band Risk"]
    )

    with tab_region:
        seg_reg = segment_portfolio(df, "region").sort_values(
            "pure_premium_relativity", ascending=False
        )
        _plot_relativity_chart(
            seg_reg, "region", "Regional Risk Relativities (1.00x = Portfolio Avg)", key="ra_reg_chart"
        )
        render_section_heading("Regional Experience & Relativities")
        render_data_table(_format_segment_table(seg_reg, "region"), key="ra_reg_table")

    with tab_type:
        seg_type = segment_portfolio(df, "policy_type").sort_values(
            "pure_premium_relativity", ascending=False
        )
        _plot_relativity_chart(
            seg_type, "policy_type", "Policy-Type Risk Relativities (1.00x = Portfolio Avg)", key="ra_type_chart"
        )
        render_section_heading("Policy-Type Experience & Relativities")
        render_data_table(_format_segment_table(seg_type, "policy_type"), key="ra_type_table")

    with tab_age:
        seg_age = segment_portfolio(df, "age_band")
        _plot_relativity_chart(
            seg_age, "age_band", "Age-Band Risk Relativities (1.00x = Portfolio Avg)", key="ra_age_chart"
        )
        render_section_heading("Age-Band Experience & Relativities")
        render_data_table(_format_segment_table(seg_age, "age_band"), key="ra_age_table")
