"""Actuarial Reports & Export dashboard view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from acturisk.modelling.predictive import ModellingResult
from acturisk.reporting.exporter import (
    build_actual_vs_predicted_df,
    build_model_evaluation_df,
    build_policy_type_segmentation_df,
    build_portfolio_summary_df,
    build_regional_segmentation_df,
    export_actuarial_markdown_report,
    export_dataframe_to_csv,
)
from acturisk.ui.components import (
    render_csv_download_button,
    render_data_table,
    render_markdown_download_button,
    render_page_header,
    render_section_heading,
)


def render(
    df: pd.DataFrame,
    modelling_result: ModellingResult | None,
) -> None:
    """Render the Actuarial Reports & Export module."""
    render_page_header(
        "Actuarial Reports",
        "Structured portfolio summaries, segmentation tables, model evaluation reports, and CSV/Markdown exports.",
    )

    if df.empty:
        st.warning("No policies match the current sidebar filters. Adjust filters to generate reports.")
        return

    summary_df = build_portfolio_summary_df(df)
    regional_df = build_regional_segmentation_df(df)
    policy_df = build_policy_type_segmentation_df(df)

    md_report = export_actuarial_markdown_report(df, modelling_result=modelling_result)
    render_markdown_download_button(
        label="Download Full Actuarial Report (Markdown)",
        markdown_data=md_report,
        file_name="acturisk_actuarial_report.md",
        key="rep_dl_md",
    )

    tab_sum, tab_reg, tab_pol, tab_mod = st.tabs(
        [
            "Portfolio Summary",
            "Regional Report",
            "Policy-Type Report",
            "Model Evaluation & AvP",
        ]
    )

    with tab_sum:
        render_section_heading("Executive Portfolio Summary")
        render_data_table(summary_df, key="rep_summary_tbl")
        render_csv_download_button(
            "Download Portfolio Summary (CSV)",
            export_dataframe_to_csv(summary_df),
            "acturisk_portfolio_summary.csv",
            key="rep_dl_sum",
        )

    with tab_reg:
        render_section_heading("Regional Segmentation Report")
        render_data_table(regional_df, key="rep_regional_tbl")
        render_csv_download_button(
            "Download Regional Report (CSV)",
            export_dataframe_to_csv(regional_df),
            "acturisk_regional_segmentation.csv",
            key="rep_dl_reg",
        )

    with tab_pol:
        render_section_heading("Policy-Type Segmentation Report")
        render_data_table(policy_df, key="rep_policy_tbl")
        render_csv_download_button(
            "Download Policy-Type Report (CSV)",
            export_dataframe_to_csv(policy_df),
            "acturisk_policy_type_segmentation.csv",
            key="rep_dl_pol",
        )

    with tab_mod:
        if modelling_result is None:
            st.info("Model evaluation reports are unavailable because predictive models were not loaded.")
        else:
            eval_df = build_model_evaluation_df(modelling_result)
            avp_df = build_actual_vs_predicted_df(modelling_result, group_by="policy_type")

            render_section_heading("Model Evaluation Report (Train vs. Holdout)")
            render_data_table(eval_df, key="rep_eval_tbl")
            render_csv_download_button(
                "Download Model Evaluation (CSV)",
                export_dataframe_to_csv(eval_df),
                "acturisk_model_evaluation.csv",
                key="rep_dl_eval",
            )

            render_section_heading("Holdout Actual vs. Predicted Report")
            render_data_table(avp_df, key="rep_avp_tbl")
            render_csv_download_button(
                "Download Actual vs. Predicted (CSV)",
                export_dataframe_to_csv(avp_df),
                "acturisk_actual_vs_predicted.csv",
                key="rep_dl_avp",
            )
