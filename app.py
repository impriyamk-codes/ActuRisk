"""ActuRisk – Insurance Analytics & Actuarial Intelligence Platform.

Thin Streamlit entry point handling page configuration, cached synthetic data
loading/validation, cached baseline model training, navigation, and global
synthetic-data disclaimers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure src/ is importable when launched via `streamlit run app.py`
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from acturisk.config import DEFAULT_NUM_POLICIES, PORTFOLIO_DISCLAIMER, RANDOM_SEED
from acturisk.data.generator import generate_synthetic_portfolio
from acturisk.data.validator import PortfolioValidationError, validate_portfolio_data
from acturisk.modelling.predictive import ModellingResult, train_frequency_severity_models
from acturisk.ui.components import render_disclaimer_banner, render_sidebar_filters
from acturisk.ui.theme import inject_custom_css, render_brand_header
from acturisk.ui.views import (
    actuarial_reports,
    claims_analysis,
    portfolio_overview,
    predictive_modelling,
    premium_calculator,
    risk_analysis,
)

PAGES: tuple[str, ...] = (
    "Portfolio Overview",
    "Claims Analysis",
    "Risk Analysis",
    "Premium Calculator",
    "Predictive Modelling",
    "Actuarial Reports",
)


@st.cache_data(show_spinner=False)
def load_validated_portfolio(
    num_policies: int = DEFAULT_NUM_POLICIES,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate and validate the synthetic Indian non-life portfolio once."""
    raw_df = generate_synthetic_portfolio(num_policies=num_policies, seed=seed)
    validation = validate_portfolio_data(raw_df, strict=True)
    return validation.clean_df


@st.cache_resource(show_spinner=False)
def get_trained_models(df: pd.DataFrame, seed: int = RANDOM_SEED) -> ModellingResult:
    """Train and cache the exploratory frequency-severity models once."""
    return train_frequency_severity_models(df, seed=seed)


def main() -> None:
    """Configure page, load cached data/models, and route to the active module."""
    st.set_page_config(
        page_title="ActuRisk | Insurance Analytics & Actuarial Intelligence",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()

    with st.sidebar:
        render_brand_header()
        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            index=0,
            key="nav_page",
        )
        st.markdown("---")

    try:
        portfolio_df = load_validated_portfolio()
    except PortfolioValidationError as exc:
        st.error(f"Portfolio data validation failed: {exc}")
        return
    except Exception:
        st.error(
            "An unexpected error occurred while initializing the synthetic portfolio. "
            "Please check the configuration and restart the application."
        )
        return

    try:
        modelling_result: ModellingResult | None = get_trained_models(portfolio_df)
    except Exception:
        modelling_result = None
        st.warning(
            "Predictive baseline models could not be initialized. "
            "Portfolio analytics remain available."
        )

    filtered_df = render_sidebar_filters(portfolio_df)

    with st.sidebar:
        st.markdown("---")
        st.caption(PORTFOLIO_DISCLAIMER)

    if selected_page == "Portfolio Overview":
        portfolio_overview.render(filtered_df)
    elif selected_page == "Claims Analysis":
        claims_analysis.render(filtered_df)
    elif selected_page == "Risk Analysis":
        risk_analysis.render(filtered_df)
    elif selected_page == "Premium Calculator":
        premium_calculator.render(modelling_result)
    elif selected_page == "Predictive Modelling":
        predictive_modelling.render(modelling_result)
    elif selected_page == "Actuarial Reports":
        actuarial_reports.render(filtered_df, modelling_result)

    render_disclaimer_banner(PORTFOLIO_DISCLAIMER, title="Synthetic Data Notice")


if __name__ == "__main__":
    main()
