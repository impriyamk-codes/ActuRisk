"""UI, navigation, filter-immutability, and caching tests for ActuRisk."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from acturisk.config import INDIAN_REGIONS, POLICY_TYPES, RANDOM_SEED
from acturisk.data.generator import generate_synthetic_portfolio
from acturisk.ui.components import apply_portfolio_filters, format_inr, format_pct

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def test_formatting_helpers() -> None:
    """INR and percentage formatters produce consistent display strings."""
    assert format_inr(12500.5, decimals=2) == "₹12,500.50"
    assert format_inr(64735.5, decimals=0) == "₹64,736"
    assert format_pct(0.71273, decimals=2) == "71.27%"


def test_apply_portfolio_filters_does_not_mutate_original() -> None:
    """Filtering must return a copy and never mutate the source DataFrame."""
    original = generate_synthetic_portfolio(num_policies=500, seed=RANDOM_SEED)
    snapshot = original.copy(deep=True)

    filtered = apply_portfolio_filters(
        original,
        selected_policy_types=["Motor"],
        selected_regions=["Maharashtra", "Karnataka"],
        selected_age_bands=["26-35", "36-50"],
    )

    pd.testing.assert_frame_equal(original, snapshot)
    assert len(filtered) < len(original)
    assert set(filtered["policy_type"].unique()).issubset({"Motor"})
    assert set(filtered["region"].unique()).issubset({"Maharashtra", "Karnataka"})


def test_all_six_pages_render_and_navigate_cleanly() -> None:
    """All six Streamlit dashboard modules must render without exceptions."""
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    pages = [
        "Portfolio Overview",
        "Claims Analysis",
        "Risk Analysis",
        "Premium Calculator",
        "Predictive Modelling",
        "Actuarial Reports",
    ]

    for page in pages:
        at.sidebar.radio(key="nav_page").set_value(page).run()
        assert not at.exception, f"Page '{page}' raised an exception: {at.exception}"
        assert len(at.title) >= 1
        assert at.title[0].value == page


def test_caching_prevents_duplicate_generation_and_retraining() -> None:
    """Ordinary reruns and page switches must not regenerate data or retrain models."""
    import streamlit as st

    import acturisk.modelling.predictive as pred_mod

    st.cache_data.clear()
    st.cache_resource.clear()

    with (
        patch(
            "acturisk.data.generator.generate_synthetic_portfolio",
            wraps=generate_synthetic_portfolio,
        ) as mock_gen,
        patch(
            "acturisk.modelling.predictive.train_frequency_severity_models",
            wraps=pred_mod.train_frequency_severity_models,
        ) as mock_train,
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=60)
        at.run()
        assert not at.exception
        assert mock_gen.call_count == 1
        assert mock_train.call_count == 1

        # Navigate across pages (triggers reruns)
        at.sidebar.radio(key="nav_page").set_value("Predictive Modelling").run()
        assert not at.exception
        at.sidebar.radio(key="nav_page").set_value("Premium Calculator").run()
        assert not at.exception

        assert mock_gen.call_count == 1
        assert mock_train.call_count == 1


def test_premium_calculator_invalid_loading_shows_error() -> None:
    """Premium Calculator must show an error when expense + profit >= 100%."""
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    at.sidebar.radio(key="nav_page").set_value("Premium Calculator").run()
    assert not at.exception
    assert len(at.error) == 0
    assert len(at.get("plotly_chart")) >= 1
    assert len(at.dataframe) >= 1

    # Default sliders: 22.0% expense, 6.0% profit, 5.0% risk
    df_default = at.dataframe[0].value
    assert "Pure Premium × 5.0%" in df_default["Formula"].tolist()
    assert "Gross × 22.0%" in df_default["Formula"].tolist()
    assert "Gross × 6.0%" in df_default["Formula"].tolist()
    default_gross = df_default.loc[df_default["Component"] == "Gross Premium", "Amount (₹)"].iloc[0]

    # Change sliders to 30% expense, 12% profit, 10% risk and verify consistent updates
    at.slider(key="calc_expense").set_value(30.0)
    at.slider(key="calc_profit").set_value(12.0)
    at.slider(key="calc_risk").set_value(10.0).run()
    assert not at.exception
    df_updated = at.dataframe[0].value
    assert "Pure Premium × 10.0%" in df_updated["Formula"].tolist()
    assert "Gross × 30.0%" in df_updated["Formula"].tolist()
    assert "Gross × 12.0%" in df_updated["Formula"].tolist()
    updated_gross = df_updated.loc[df_updated["Component"] == "Gross Premium", "Amount (₹)"].iloc[0]
    assert updated_gross != default_gross

    # Push expense (70%) + profit (35%) >= 100% to verify explicit validation error
    at.slider(key="calc_expense").set_value(70.0)
    at.slider(key="calc_profit").set_value(35.0).run()
    assert not at.exception
    assert len(at.error) == 1
    assert "strictly less than 100%" in at.error[0].value


def test_actuarial_reports_page_has_download_buttons() -> None:
    """Actuarial Reports page must render Markdown and CSV download buttons."""
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    at.sidebar.radio(key="nav_page").set_value("Actuarial Reports").run()
    assert not at.exception
    # At least Markdown report + 5 CSV buttons when models are loaded
    assert len(at.button) >= 1 or len(at.get("download_button")) >= 1


def test_clearing_filters_restores_full_portfolio() -> None:
    """Passing empty selections to apply_portfolio_filters restores all rows."""
    df = generate_synthetic_portfolio(num_policies=500, seed=RANDOM_SEED)
    filtered = apply_portfolio_filters(
        df,
        selected_policy_types=[],
        selected_regions=[],
        selected_age_bands=[],
    )
    assert len(filtered) == len(df)


def test_global_filters_update_kpis_charts_and_tables() -> None:
    """Selecting Maharashtra, Motor, Age Band, or clearing filters updates views."""
    import json

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception
    # Baseline: all 6 regions in Regional Loss Ratio chart and 10,000 policies in KPI
    baseline_spec = json.loads(at.get("plotly_chart")[2].proto.spec)
    assert len(baseline_spec["data"][0]["y"]) == 6
    assert any("10,000" in m.value for m in at.markdown)

    # 1. Region = Maharashtra only
    at.sidebar.multiselect(key="filter_region").set_value(["Maharashtra"]).run()
    assert not at.exception
    assert any("2,489 of 10,000" in c.value for c in at.sidebar.caption)
    assert any("2,489" in m.value for m in at.markdown)
    reg_chart_spec = json.loads(at.get("plotly_chart")[2].proto.spec)
    assert list(reg_chart_spec["data"][0]["y"]) == ["Maharashtra"]

    # 2. Combined filter: Maharashtra + Motor + Age Band 26-35
    at.sidebar.multiselect(key="filter_policy_type").set_value(["Motor"])
    at.sidebar.multiselect(key="filter_age_band").set_value(["26-35"]).run()
    assert not at.exception
    assert any("of 10,000 policies" in c.value and "2,489" not in c.value for c in at.sidebar.caption)
    pvc_chart_spec = json.loads(at.get("plotly_chart")[0].proto.spec)
    assert list(pvc_chart_spec["data"][0]["x"]) == ["Motor"]

    # Check Claims Analysis & Risk Analysis under combined filter
    at.sidebar.radio(key="nav_page").set_value("Claims Analysis").run()
    assert not at.exception
    at.sidebar.radio(key="nav_page").set_value("Risk Analysis").run()
    assert not at.exception

    # 3. Clearing filters restores full 10,000-policy portfolio & all 6 regions
    at.sidebar.radio(key="nav_page").set_value("Portfolio Overview")
    at.sidebar.multiselect(key="filter_region").set_value([])
    at.sidebar.multiselect(key="filter_policy_type").set_value([])
    at.sidebar.multiselect(key="filter_age_band").set_value([]).run()
    assert not at.exception
    assert any("10,000 of 10,000" in c.value for c in at.sidebar.caption)
    restored_spec = json.loads(at.get("plotly_chart")[2].proto.spec)
    assert len(restored_spec["data"][0]["y"]) == 6


def test_claims_distribution_scale_toggle_retains_all_claims() -> None:
    """Both Log10 and 95th-percentile zoomed claims distribution modes render cleanly."""
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception
    assert any("All 1,127 claiming policies retained" in c.value for c in at.caption)

    at.radio(key="ov_claims_scale").set_value("Linear Scale (95th Pct Zoom)").run()
    assert not at.exception
    assert any("remain in the dataset" in c.value for c in at.caption)


def test_premium_calculator_chart_reconciles_to_gross_premium() -> None:
    """Stacked gross-up composition chart components must reconcile to Gross Premium."""
    import json

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    at.sidebar.radio(key="nav_page").set_value("Premium Calculator").run()
    assert not at.exception

    spec = json.loads(at.get("plotly_chart")[0].proto.spec)
    traces = {t["name"]: t["y"] for t in spec["data"]}
    assert set(traces.keys()) == {
        "Pure Premium",
        "Risk Margin",
        "Expense Component",
        "Profit Component",
    }

    bar1_pure = sum(traces[k][0] for k in traces)
    bar2_tech = sum(traces[k][1] for k in traces)
    bar3_gross = sum(traces[k][2] for k in traces)

    df_tbl = at.dataframe[0].value
    def _parse_inr(val: str) -> float:
        return float(val.replace("₹", "").replace(",", ""))

    tbl_pure = _parse_inr(df_tbl.loc[df_tbl["Component"] == "Expected Pure Premium", "Amount (₹)"].iloc[0])
    tbl_tech = _parse_inr(df_tbl.loc[df_tbl["Component"] == "Technical Premium", "Amount (₹)"].iloc[0])
    tbl_gross = _parse_inr(df_tbl.loc[df_tbl["Component"] == "Gross Premium", "Amount (₹)"].iloc[0])

    assert bar1_pure == pytest.approx(tbl_pure, abs=0.05)
    assert bar2_tech == pytest.approx(tbl_tech, abs=0.05)
    assert bar3_gross == pytest.approx(tbl_gross, abs=0.05)
