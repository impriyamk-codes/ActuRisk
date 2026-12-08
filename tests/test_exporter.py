"""Unit tests for actuarial reporting tables, CSV export, and Markdown report."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from acturisk.config import CURRENCY_SYMBOL, RANDOM_SEED
from acturisk.data.generator import generate_synthetic_portfolio
from acturisk.modelling.predictive import train_frequency_severity_models
from acturisk.reporting.exporter import (
    build_actual_vs_predicted_df,
    build_model_evaluation_df,
    build_policy_type_segmentation_df,
    build_portfolio_summary_df,
    build_regional_segmentation_df,
    export_actuarial_markdown_report,
    export_dataframe_to_csv,
)


def test_summary_and_segmentation_report_builders() -> None:
    """Portfolio summary, regional, and policy-type report tables build cleanly."""
    df = generate_synthetic_portfolio(num_policies=1_000, seed=RANDOM_SEED)

    summary_df = build_portfolio_summary_df(df)
    assert list(summary_df.columns) == ["Metric", "Value", "Unit"]
    assert len(summary_df) == 12

    reg_df = build_regional_segmentation_df(df)
    assert "region" in reg_df.columns
    assert len(reg_df) == 6

    pol_df = build_policy_type_segmentation_df(df)
    assert "policy_type" in pol_df.columns
    assert len(pol_df) == 4


def test_model_evaluation_and_actual_vs_predicted_exports() -> None:
    """Model evaluation and actual-vs-predicted tables reconcile with holdout."""
    df = generate_synthetic_portfolio(num_policies=1_500, seed=RANDOM_SEED)
    modelling_res = train_frequency_severity_models(df, test_size=0.20, seed=RANDOM_SEED)

    eval_df = build_model_evaluation_df(modelling_res)
    assert len(eval_df) == 6
    assert set(eval_df["Split"].unique()) == {"Train", "Holdout"}

    avp_df = build_actual_vs_predicted_df(modelling_res, group_by="policy_type")
    assert len(avp_df) == 4
    assert avp_df["holdout_policies"].sum() == len(modelling_res.test_indices)

    with pytest.raises(ValueError, match="not found"):
        build_actual_vs_predicted_df(modelling_res, group_by="invalid_column")


def test_csv_and_markdown_exports() -> None:
    """CSV export round-trips via pandas and Markdown export includes key sections."""
    df = generate_synthetic_portfolio(num_policies=1_500, seed=RANDOM_SEED)
    modelling_res = train_frequency_severity_models(df, test_size=0.20, seed=RANDOM_SEED)

    pol_df = build_policy_type_segmentation_df(df)
    csv_text = export_dataframe_to_csv(pol_df)
    parsed = pd.read_csv(io.StringIO(csv_text))
    assert len(parsed) == len(pol_df)
    assert list(parsed.columns) == list(pol_df.columns)

    with pytest.raises(ValueError, match="DataFrame"):
        export_dataframe_to_csv("not_a_dataframe")  # type: ignore[arg-type]

    md_with_model = export_actuarial_markdown_report(df, modelling_res)
    assert "# ActuRisk" in md_with_model
    assert CURRENCY_SYMBOL in md_with_model
    assert "Exploratory Predictive Modelling Evaluation" in md_with_model
    assert "Educational Analytical Baseline" in md_with_model

    md_without_model = export_actuarial_markdown_report(df, modelling_result=None)
    assert "Executive Portfolio Summary" in md_without_model
    assert "Exploratory Predictive Modelling Evaluation" not in md_without_model
