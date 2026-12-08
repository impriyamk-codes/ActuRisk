"""Reusable UI components, INR formatters, and filter helpers for ActuRisk."""

from __future__ import annotations

from html import escape
from typing import Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from acturisk.actuarial.segmentation import add_age_bands
from acturisk.config import AGE_LABELS, CURRENCY_SYMBOL, INDIAN_REGIONS, POLICY_TYPES
from acturisk.ui.theme import apply_plotly_theme


def format_inr(value: float, decimals: int = 2) -> str:
    """Format a numeric amount in INR (₹) with standard comma grouping."""
    if decimals == 0:
        return f"{CURRENCY_SYMBOL}{value:,.0f}"
    return f"{CURRENCY_SYMBOL}{value:,.{decimals}f}"


def format_pct(ratio: float, decimals: int = 2) -> str:
    """Format a decimal ratio (e.g., 0.7127) as a percentage string."""
    return f"{ratio * 100:.{decimals}f}%"


def render_page_header(title: str, description: str) -> None:
    """Render a consistent top-of-page title and concise description."""
    st.title(title)
    st.caption(description)


def render_section_heading(title: str, subtitle: str | None = None) -> None:
    """Render a restrained section heading with optional subtitle."""
    sub_html = f"<p>{escape(subtitle)}</p>" if subtitle else ""
    st.markdown(
        f'<div class="section-heading"><h3>{escape(title)}</h3>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtext: str | None = None,
    accent: str = "primary",
    help_text: str | None = None,
) -> None:
    """Render a single styled KPI card with optional subtext and tooltip."""
    valid_accents = {"primary", "red", "positive", "warning", "negative"}
    accent_class = f"kpi-accent-{accent}" if accent in valid_accents else "kpi-accent-primary"
    sub_html = f'<div class="kpi-subtext">{escape(subtext)}</div>' if subtext else ""
    title_attr = f' title="{escape(help_text)}"' if help_text else ""
    st.markdown(
        f"""
        <div class="kpi-card {accent_class}"{title_attr}>
            <div class="kpi-label">{escape(label)}</div>
            <div class="kpi-value">{escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(cards: Sequence[dict], columns_per_row: int = 4) -> None:
    """Render a responsive grid of KPI cards."""
    for start in range(0, len(cards), columns_per_row):
        chunk = cards[start : start + columns_per_row]
        cols = st.columns(len(chunk))
        for col, card in zip(cols, chunk):
            with col:
                render_kpi_card(
                    label=card["label"],
                    value=card["value"],
                    subtext=card.get("subtext"),
                    accent=card.get("accent", "primary"),
                    help_text=card.get("help_text"),
                )


def render_chart(
    fig: go.Figure,
    title: str | None = None,
    caption: str | None = None,
    key: str | None = None,
) -> None:
    """Render a themed Plotly chart inside a clean container."""
    apply_plotly_theme(fig, title=title)
    st.plotly_chart(fig, width="stretch", key=key)
    if caption:
        st.caption(caption)


def render_data_table(
    df: pd.DataFrame,
    hide_index: bool = True,
    key: str | None = None,
) -> None:
    """Render a full-width, clean Streamlit dataframe."""
    st.dataframe(df, width="stretch", hide_index=hide_index, key=key)


def render_disclaimer_banner(text: str, title: str = "Note") -> None:
    """Render a restrained disclaimer or methodology note banner."""
    st.markdown(
        f'<div class="acturisk-banner"><strong>{escape(title)}:</strong> {escape(text)}</div>',
        unsafe_allow_html=True,
    )


def render_metric_explanations(items: dict[str, str], label: str = "Metric Definitions & Formulas") -> None:
    """Render an expandable glossary of actuarial definitions."""
    with st.expander(label, expanded=False):
        for metric_name, explanation in items.items():
            st.markdown(f"- **{metric_name}**: {explanation}")


def render_csv_download_button(
    label: str,
    csv_data: str,
    file_name: str,
    key: str | None = None,
) -> None:
    """Render a standardized CSV download button."""
    st.download_button(
        label=label,
        data=csv_data.encode("utf-8"),
        file_name=file_name,
        mime="text/csv",
        key=key,
    )


def render_markdown_download_button(
    label: str,
    markdown_data: str,
    file_name: str,
    key: str | None = None,
) -> None:
    """Render a standardized Markdown download button."""
    st.download_button(
        label=label,
        data=markdown_data.encode("utf-8"),
        file_name=file_name,
        mime="text/markdown",
        key=key,
    )


def apply_portfolio_filters(
    df: pd.DataFrame,
    selected_policy_types: Sequence[str] | None,
    selected_regions: Sequence[str] | None,
    selected_age_bands: Sequence[str] | None,
) -> pd.DataFrame:
    """Return a filtered copy of df without mutating the original DataFrame.

    An empty or None selection for any dimension is treated as 'All' (no filter
    on that dimension) so clearing a filter restores the full portfolio.
    """
    work = add_age_bands(df) if "age_band" not in df.columns else df.copy()
    mask = pd.Series(True, index=work.index)
    if selected_policy_types:
        mask &= work["policy_type"].isin(selected_policy_types)
    if selected_regions:
        mask &= work["region"].isin(selected_regions)
    if selected_age_bands:
        mask &= work["age_band"].isin(selected_age_bands)
    return work.loc[mask].copy().reset_index(drop=True)


def render_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Render sidebar portfolio filters and return a filtered DataFrame copy."""
    st.sidebar.markdown("### Portfolio Filters")

    available_types = [t for t in POLICY_TYPES if t in set(df["policy_type"].unique())]
    if not available_types:
        available_types = sorted(df["policy_type"].unique().tolist())

    available_regions = [r for r in INDIAN_REGIONS if r in set(df["region"].unique())]
    if not available_regions:
        available_regions = sorted(df["region"].unique().tolist())

    available_ages = list(AGE_LABELS)

    def _reset_filters() -> None:
        st.session_state["filter_policy_type"] = available_types
        st.session_state["filter_region"] = available_regions
        st.session_state["filter_age_band"] = available_ages

    selected_types = st.sidebar.multiselect(
        "Policy Type",
        options=available_types,
        default=available_types,
        key="filter_policy_type",
        help="Leave empty or reset to include all policy types.",
    )
    selected_regions = st.sidebar.multiselect(
        "Region (India)",
        options=available_regions,
        default=available_regions,
        key="filter_region",
        help="Leave empty or reset to include all regions.",
    )
    selected_ages = st.sidebar.multiselect(
        "Age Band",
        options=available_ages,
        default=available_ages,
        key="filter_age_band",
        help="Leave empty or reset to include all age bands.",
    )

    st.sidebar.button(
        "Reset All Filters",
        on_click=_reset_filters,
        key="btn_reset_filters",
    )

    filtered = apply_portfolio_filters(
        df=df,
        selected_policy_types=selected_types,
        selected_regions=selected_regions,
        selected_age_bands=selected_ages,
    )
    st.sidebar.caption(f"Active selection: {len(filtered):,} of {len(df):,} policies")
    return filtered
