"""UI theme, CSS styling, brand header, and Plotly layout helpers for ActuRisk."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from acturisk.config import THEME_PALETTE

CHART_COLOR_SEQUENCE: tuple[str, ...] = (
    "#C62828",  # Primary deep red
    "#EF5350",  # Accent crimson/coral red
    "#64748B",  # Neutral slate
    "#10B981",  # Positive emerald
    "#F59E0B",  # Warning amber
    "#AAB4C5",  # Muted light slate
)


def inject_custom_css() -> None:
    """Inject restrained dark navy and deep-red CSS styling into the Streamlit app."""
    p = THEME_PALETTE
    st.markdown(
        f"""
        <style>
        /* Main app & typography */
        .stApp {{
            background-color: {p["bg_primary"]};
            color: {p["text_primary"]};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {p["bg_secondary"]};
            border-right: 1px solid {p["border"]};
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1360px;
        }}
        a {{
            color: {p["accent_hover"]};
        }}
        a:hover {{
            color: {p["text_primary"]};
        }}

        /* Brand wordmark */
        .acturisk-brand {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
            padding: 0.25rem 0 0.75rem 0;
            border-bottom: 1px solid {p["border"]};
            margin-bottom: 1rem;
        }}
        .acturisk-mark {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 34px;
            height: 34px;
            border-radius: 6px;
            background-color: {p["accent_soft"]};
            border: 1px solid {p["accent_primary"]};
            color: {p["accent_hover"]};
            font-weight: 700;
            font-size: 0.95rem;
            letter-spacing: 0.04em;
        }}
        .acturisk-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: {p["text_primary"]};
            line-height: 1.15;
            letter-spacing: -0.01em;
        }}
        .acturisk-subtitle {{
            font-size: 0.75rem;
            color: {p["text_secondary"]};
            letter-spacing: 0.02em;
        }}

        /* Interactive controls: buttons, download buttons, tabs, multiselect tags */
        .stButton > button,
        .stDownloadButton > button {{
            background-color: {p["bg_card"]};
            color: {p["text_primary"]};
            border: 1px solid {p["border"]};
            border-radius: 6px;
        }}
        .stButton > button:hover,
        .stDownloadButton > button:hover {{
            background-color: {p["accent_soft"]};
            border-color: {p["accent_primary"]};
            color: {p["text_primary"]};
        }}
        .stButton > button:focus,
        .stDownloadButton > button:focus {{
            border-color: {p["accent_hover"]};
            box-shadow: 0 0 0 1px {p["accent_primary"]};
        }}
        button[data-baseweb="tab"] {{
            color: {p["text_secondary"]};
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {p["text_primary"]};
            border-bottom-color: {p["accent_primary"]} !important;
        }}
        button[data-baseweb="tab"]:hover {{
            color: {p["accent_hover"]};
        }}
        span[data-baseweb="tag"] {{
            background-color: {p["accent_soft"]} !important;
            border: 1px solid {p["accent_primary"]} !important;
            color: {p["text_primary"]} !important;
        }}

        /* KPI cards */
        .kpi-card {{
            background-color: {p["bg_card"]};
            border: 1px solid {p["border"]};
            border-radius: 8px;
            padding: 0.95rem 1.05rem;
            margin-bottom: 0.65rem;
        }}
        .kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {p["text_secondary"]};
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.45rem;
            font-weight: 700;
            color: {p["text_primary"]};
            line-height: 1.2;
            font-variant-numeric: tabular-nums;
        }}
        .kpi-subtext {{
            font-size: 0.76rem;
            color: {p["text_secondary"]};
            margin-top: 0.3rem;
        }}
        .kpi-accent-positive {{ border-left: 3px solid {p["positive"]}; }}
        .kpi-accent-warning {{ border-left: 3px solid {p["warning"]}; }}
        .kpi-accent-negative {{ border-left: 3px solid {p["negative"]}; }}
        .kpi-accent-primary,
        .kpi-accent-red {{ border-left: 3px solid {p["accent_primary"]}; }}

        /* Section headers & disclaimers */
        .section-heading {{
            margin-top: 1.25rem;
            margin-bottom: 0.65rem;
            padding-bottom: 0.4rem;
            border-bottom: 1px solid {p["border"]};
        }}
        .section-heading h3 {{
            margin: 0;
            font-size: 1.08rem;
            font-weight: 600;
            color: {p["text_primary"]};
        }}
        .section-heading p {{
            margin: 0.2rem 0 0 0;
            font-size: 0.84rem;
            color: {p["text_secondary"]};
        }}
        .acturisk-banner {{
            background-color: {p["bg_secondary"]};
            border: 1px solid {p["border"]};
            border-left: 3px solid {p["accent_primary"]};
            border-radius: 6px;
            padding: 0.75rem 1rem;
            font-size: 0.84rem;
            color: {p["text_secondary"]};
            margin: 0.75rem 0;
        }}
        .acturisk-banner strong {{
            color: {p["text_primary"]};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand_header() -> None:
    """Render the ActuRisk wordmark in the sidebar."""
    st.markdown(
        """
        <div class="acturisk-brand">
            <div class="acturisk-mark">AR</div>
            <div>
                <div class="acturisk-title">ActuRisk</div>
                <div class="acturisk-subtitle">Actuarial Intelligence Platform</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, title: str | None = None) -> go.Figure:
    """Apply consistent dark navy/slate and deep-red styling to a Plotly figure."""
    p = THEME_PALETTE
    layout_kwargs: dict = {
        "paper_bgcolor": p["bg_card"],
        "plot_bgcolor": p["bg_card"],
        "font": {"color": p["text_primary"], "family": "sans-serif", "size": 12},
        "margin": {"l": 56, "r": 32, "t": 58 if title else 28, "b": 64},
        "legend": {
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": p["text_secondary"], "size": 11},
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "right",
            "x": 1.0,
        },
        "xaxis": {
            "gridcolor": p["border"],
            "zerolinecolor": p["border"],
            "tickfont": {"color": p["text_secondary"]},
            "title_font": {"color": p["text_secondary"]},
            "automargin": True,
        },
        "yaxis": {
            "gridcolor": p["border"],
            "zerolinecolor": p["border"],
            "tickfont": {"color": p["text_secondary"]},
            "title_font": {"color": p["text_secondary"]},
            "automargin": True,
        },
    }
    if title:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"size": 14, "color": p["text_primary"]},
            "x": 0.02,
            "xanchor": "left",
        }
    fig.update_layout(**layout_kwargs)
    return fig
