"""Prospective Premium Calculator dashboard view."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from acturisk.actuarial.pricing import PricingAssumptions, price_policy
from acturisk.config import (
    AGE_MAX,
    AGE_MIN,
    DEFAULT_EXPENSE_LOADING,
    DEFAULT_PROFIT_LOADING,
    DEFAULT_RISK_MARGIN,
    INDIAN_REGIONS,
    POLICY_TYPES,
    THEME_PALETTE,
)
from acturisk.modelling.predictive import ModellingResult, predict_risk_profile
from acturisk.ui.components import (
    format_inr,
    format_pct,
    render_chart,
    render_data_table,
    render_disclaimer_banner,
    render_kpi_row,
    render_page_header,
    render_section_heading,
)
from acturisk.ui.theme import CHART_COLOR_SEQUENCE


def render(modelling_result: ModellingResult | None) -> None:
    """Render the Prospective Premium Calculator module."""
    render_page_header(
        "Premium Calculator",
        "Prospective premium build-up combining exploratory frequency-severity predictions with configurable actuarial loadings.",
    )

    render_disclaimer_banner(
        "This calculator produces an educational estimate derived from synthetic Indian "
        "non-life data and baseline Scikit-learn models. It is NOT a real insurance quote "
        "or an approved underwriting tariff.",
        title="Educational Estimate Disclaimer",
    )

    if modelling_result is None:
        st.error(
            "Predictive models are unavailable, so risk-based frequency and severity "
            "cannot be inferred. Please verify that the portfolio data and models loaded cleanly."
        )
        return

    render_section_heading("Risk Profile & Pricing Assumptions")

    col_in1, col_in2, col_in3 = st.columns(3)
    with col_in1:
        age = st.number_input(
            "Policyholder Age",
            min_value=AGE_MIN,
            max_value=AGE_MAX,
            value=35,
            step=1,
            key="calc_age",
        )
        exposure = st.slider(
            "Policy Exposure (Years)",
            min_value=0.05,
            max_value=1.00,
            value=1.00,
            step=0.05,
            key="calc_exposure",
        )

    with col_in2:
        region = st.selectbox("Region (India)", options=list(INDIAN_REGIONS), key="calc_region")
        policy_type = st.selectbox("Policy Type", options=list(POLICY_TYPES), key="calc_policy_type")

    with col_in3:
        expense_pct = st.slider(
            "Expense Loading (% of Gross)",
            min_value=0.0,
            max_value=80.0,
            value=float(DEFAULT_EXPENSE_LOADING * 100.0),
            step=1.0,
            key="calc_expense",
        )
        profit_pct = st.slider(
            "Profit Loading (% of Gross)",
            min_value=0.0,
            max_value=40.0,
            value=float(DEFAULT_PROFIT_LOADING * 100.0),
            step=1.0,
            key="calc_profit",
        )
        risk_pct = st.slider(
            "Risk Margin (% on Pure Premium)",
            min_value=0.0,
            max_value=30.0,
            value=float(DEFAULT_RISK_MARGIN * 100.0),
            step=1.0,
            key="calc_risk",
        )

    expense_loading = expense_pct / 100.0
    profit_loading = profit_pct / 100.0
    risk_margin = risk_pct / 100.0

    if expense_loading + profit_loading >= 1.0:
        st.error(
            "Invalid loading assumptions: Expense Loading + Profit Loading must be "
            f"strictly less than 100% (currently {expense_pct + profit_pct:.1f}%)."
        )
        return

    try:
        risk_pred = predict_risk_profile(
            result=modelling_result,
            age=int(age),
            region=str(region),
            policy_type=str(policy_type),
        )
        assumptions = PricingAssumptions(
            expense_loading=expense_loading,
            profit_loading=profit_loading,
            risk_margin=risk_margin,
            exposure=float(exposure),
        )
        quote = price_policy(
            expected_frequency=risk_pred["predicted_frequency"],
            expected_severity=risk_pred["predicted_severity"],
            assumptions=assumptions,
        )
    except Exception as exc:
        st.error(f"Unable to compute prospective premium quote: {exc}")
        return

    render_section_heading("Prospective Quote Summary")

    applied_exp_pct = quote.expense_loading * 100.0
    applied_prof_pct = quote.profit_loading * 100.0
    applied_risk_pct = quote.risk_margin * 100.0

    cards = [
        {
            "label": "Predicted Frequency",
            "value": f"{quote.expected_frequency:.4f}",
            "subtext": "Annualized claims / exp-yr",
            "accent": "primary",
        },
        {
            "label": "Predicted Severity",
            "value": format_inr(quote.expected_severity, 0),
            "subtext": "Expected cost per claim",
            "accent": "primary",
        },
        {
            "label": "Expected Pure Premium",
            "value": format_inr(quote.pure_premium, 2),
            "subtext": f"For {quote.exposure:.2f} policy-year(s)",
            "accent": "primary",
        },
        {
            "label": "Risk Loading",
            "value": format_inr(quote.risk_load_amount, 2),
            "subtext": f"{applied_risk_pct:.1f}% of pure premium",
            "accent": "primary",
        },
        {
            "label": "Technical Premium",
            "value": format_inr(quote.technical_premium, 2),
            "subtext": "Pure Premium + Risk Margin",
            "accent": "primary",
        },
        {
            "label": "Gross Premium",
            "value": format_inr(quote.gross_premium, 2),
            "subtext": f"Implied Target LR: {format_pct(quote.implied_target_loss_ratio, 1)}",
            "accent": "positive",
        },
    ]
    render_kpi_row(cards, columns_per_row=3)

    tech_share_pct = (1.0 - quote.expense_loading - quote.profit_loading) * 100.0
    stages = [
        "1. Pure Premium",
        "2. Technical Premium",
        "3. Gross Premium (100%)",
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Pure Premium",
                x=stages,
                y=[quote.pure_premium, quote.pure_premium, quote.pure_premium],
                marker_color=CHART_COLOR_SEQUENCE[0],
                hovertemplate="%{x}<br>Pure Premium: ₹%{y:,.2f}<extra></extra>",
            ),
            go.Bar(
                name="Risk Margin",
                x=stages,
                y=[0.0, quote.risk_load_amount, quote.risk_load_amount],
                marker_color=CHART_COLOR_SEQUENCE[1],
                hovertemplate="%{x}<br>Risk Margin: ₹%{y:,.2f}<extra></extra>",
            ),
            go.Bar(
                name="Expense Component",
                x=stages,
                y=[0.0, 0.0, quote.expense_load_amount],
                marker_color=CHART_COLOR_SEQUENCE[2],
                hovertemplate="%{x}<br>Expense Component: ₹%{y:,.2f}<extra></extra>",
            ),
            go.Bar(
                name="Profit Component",
                x=stages,
                y=[0.0, 0.0, quote.profit_load_amount],
                marker_color=CHART_COLOR_SEQUENCE[3],
                hovertemplate="%{x}<br>Profit Component: ₹%{y:,.2f}<extra></extra>",
            ),
        ]
    )
    fig.add_annotation(
        x="1. Pure Premium",
        y=quote.pure_premium,
        text=f"<b>{format_inr(quote.pure_premium, 0)}</b>",
        showarrow=False,
        yshift=14,
        font={"color": THEME_PALETTE["text_primary"], "size": 12},
    )
    fig.add_annotation(
        x="2. Technical Premium",
        y=quote.technical_premium,
        text=f"<b>{format_inr(quote.technical_premium, 0)}</b><br>({tech_share_pct:.1f}% of Gross)",
        showarrow=False,
        yshift=20,
        font={"color": THEME_PALETTE["text_primary"], "size": 12},
    )
    fig.add_annotation(
        x="3. Gross Premium (100%)",
        y=quote.gross_premium,
        text=f"<b>{format_inr(quote.gross_premium, 0)}</b><br>(100% Gross)",
        showarrow=False,
        yshift=20,
        font={"color": THEME_PALETTE["positive"], "size": 12},
    )
    fig.update_layout(
        barmode="stack",
        height=440,
        yaxis_title="Amount (₹)",
        yaxis_range=[0, max(1.0, quote.gross_premium * 1.24)],
        xaxis_tickangle=0,
    )
    render_chart(
        fig,
        title="Gross Premium Composition & Gross-Up Bridge",
        caption=(
            f"Gross-up bridge: Pure Premium + Risk Margin = Technical Premium "
            f"({tech_share_pct:.1f}% of Gross). Gross Premium = Technical ÷ "
            f"(1 − {applied_exp_pct:.1f}% − {applied_prof_pct:.1f}%) = "
            f"{format_inr(quote.gross_premium, 2)}; Expense and Profit are shares of Gross Premium."
        ),
        key="calc_waterfall",
    )

    render_section_heading("Premium Breakdown Table")
    breakdown_df = pd.DataFrame(
        [
            ("Expected Pure Premium", "Freq × Sev × Exposure", format_inr(quote.pure_premium, 2)),
            ("Risk Margin Load", f"Pure Premium × {applied_risk_pct:.1f}%", format_inr(quote.risk_load_amount, 2)),
            ("Technical Premium", "Pure Premium + Risk Load", format_inr(quote.technical_premium, 2)),
            ("Expense Loading", f"Gross × {applied_exp_pct:.1f}%", format_inr(quote.expense_load_amount, 2)),
            ("Profit Loading", f"Gross × {applied_prof_pct:.1f}%", format_inr(quote.profit_load_amount, 2)),
            ("Gross Premium", "Technical / (1 - Exp - Profit)", format_inr(quote.gross_premium, 2)),
        ],
        columns=["Component", "Formula", "Amount (₹)"],
    )
    render_data_table(breakdown_df, key="calc_breakdown_table")
