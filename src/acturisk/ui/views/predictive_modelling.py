"""Predictive Modelling evaluation dashboard view."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from acturisk.modelling.predictive import ModellingResult, predict_risk_profile
from acturisk.reporting.exporter import (
    build_actual_vs_predicted_df,
    build_model_evaluation_df,
)
from acturisk.ui.components import (
    format_inr,
    render_chart,
    render_data_table,
    render_disclaimer_banner,
    render_kpi_row,
    render_page_header,
    render_section_heading,
)
from acturisk.ui.theme import CHART_COLOR_SEQUENCE


def render(modelling_result: ModellingResult | None) -> None:
    """Render the Predictive Modelling evaluation module."""
    render_page_header(
        "Predictive Modelling",
        "Exploratory Poisson frequency and Gamma severity baseline evaluation on train and holdout splits.",
    )

    if modelling_result is None:
        st.error("Predictive modelling results are unavailable.")
        return

    render_disclaimer_banner(modelling_result.disclaimer, title="Model Limitations")

    ft_te = modelling_result.freq_test_metrics
    sv_te = modelling_result.sev_test_metrics
    pp_te = modelling_result.pure_premium_test_comparison

    cards = [
        {
            "label": "Holdout Frequency (Obs / Pred)",
            "value": f"{ft_te.observed_frequency:.4f} / {ft_te.predicted_frequency:.4f}",
            "subtext": f"Poisson Deviance: {ft_te.mean_poisson_deviance:.4f}",
            "accent": "primary",
        },
        {
            "label": "Holdout Severity (Obs / Pred)",
            "value": f"{format_inr(sv_te.observed_severity, 0)} / {format_inr(sv_te.predicted_severity, 0)}",
            "subtext": f"Gamma Deviance: {sv_te.mean_gamma_deviance:.4f}",
            "accent": "primary",
        },
        {
            "label": "Holdout Actual Pure Premium",
            "value": format_inr(pp_te.actual_pure_premium, 2),
            "subtext": f"{pp_te.policy_count:,} holdout policies",
            "accent": "primary",
        },
        {
            "label": "Holdout Predicted Pure Premium",
            "value": format_inr(pp_te.predicted_pure_premium, 2),
            "subtext": f"Aggregate diff: {pp_te.relative_error_pct:+.2f}%",
            "accent": "warning" if abs(pp_te.relative_error_pct) > 5.0 else "positive",
        },
    ]
    render_kpi_row(cards, columns_per_row=4)

    st.info(
        f"On the 20% holdout split ({pp_te.policy_count:,} policies), the combined "
        f"predicted pure premium differs from observed experience by {pp_te.relative_error_pct:+.2f}% "
        f"({format_inr(pp_te.predicted_pure_premium, 2)} vs. {format_inr(pp_te.actual_pure_premium, 2)}). "
        "This gap reflects sampling variance in a 2,000-policy holdout set with heavy-tailed "
        "Gamma claims and L2-regularized main-effect baselines rather than a calibrated production tariff."
    )

    render_section_heading(
        "Train vs. Holdout Model Evaluation",
        "Weighted MAE, weighted RMSE, and deviance metrics evaluated separately on training and holdout splits.",
    )
    eval_df = build_model_evaluation_df(modelling_result)
    render_data_table(eval_df, key="pm_eval_table")

    render_section_heading(
        "Holdout Actual vs. Predicted Pure Premium by Policy Type",
        "Exposure-weighted comparison across lines of business on unseen holdout policies.",
    )
    avp_df = build_actual_vs_predicted_df(modelling_result, group_by="policy_type")

    col_c, col_t = st.columns([1.1, 1.0])
    with col_c:
        fig = go.Figure(
            data=[
                go.Bar(
                    name="Actual Pure Premium",
                    x=avp_df["policy_type"],
                    y=avp_df["actual_pure_premium"],
                    marker_color=CHART_COLOR_SEQUENCE[0],
                    hovertemplate="%{x}<br>Actual: ₹%{y:,.2f}<extra></extra>",
                ),
                go.Bar(
                    name="Predicted Pure Premium",
                    x=avp_df["policy_type"],
                    y=avp_df["predicted_pure_premium"],
                    marker_color=CHART_COLOR_SEQUENCE[1],
                    hovertemplate="%{x}<br>Predicted: ₹%{y:,.2f}<extra></extra>",
                ),
            ]
        )
        fig.update_layout(barmode="group", yaxis_title="Pure Premium (₹ / exp-yr)")
        render_chart(fig, title="Holdout Actual vs. Predicted Pure Premium", key="pm_avp_chart")

    with col_t:
        render_data_table(avp_df, key="pm_avp_table")

    render_section_heading(
        "Sample Risk Profile Predictions",
        "Illustrative annualized predictions across representative Indian non-life risk profiles.",
    )
    sample_profiles = [
        (24, "Delhi NCR", "Motor"),
        (38, "Maharashtra", "Motor"),
        (58, "Maharashtra", "Health"),
        (34, "Karnataka", "Home"),
        (45, "Gujarat", "Commercial"),
    ]
    sample_rows = []
    for age, region, ptype in sample_profiles:
        pred = predict_risk_profile(modelling_result, age=age, region=region, policy_type=ptype)
        sample_rows.append(
            {
                "Age": age,
                "Region": region,
                "Policy Type": ptype,
                "Predicted Frequency": round(pred["predicted_frequency"], 4),
                "Predicted Severity (₹)": round(pred["predicted_severity"], 2),
                "Predicted Pure Premium (₹)": round(pred["predicted_pure_premium"], 2),
            }
        )
    render_data_table(pd.DataFrame(sample_rows), key="pm_sample_profiles")
