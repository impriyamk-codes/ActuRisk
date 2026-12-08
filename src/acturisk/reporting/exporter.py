"""Structured actuarial reporting and export utilities (CSV and Markdown)."""

from __future__ import annotations

import pandas as pd

from acturisk.actuarial.metrics import summarize_portfolio
from acturisk.actuarial.segmentation import segment_portfolio
from acturisk.config import CURRENCY_SYMBOL, PORTFOLIO_DISCLAIMER
from acturisk.modelling.predictive import MODELLING_DISCLAIMER, ModellingResult


def build_portfolio_summary_df(df: pd.DataFrame) -> pd.DataFrame:
    """Build a single-table executive summary of observed portfolio metrics."""
    summary = summarize_portfolio(df)
    rows = [
        ("Policy Count", f"{summary.policy_count:,}", "count"),
        ("Claiming Policies", f"{summary.claiming_policy_count:,}", "count"),
        ("Claim Incidence Rate", f"{summary.claim_incidence_rate * 100:.2f}%", "ratio"),
        ("Total Exposure (Policy-Years)", f"{summary.total_exposure:,.2f}", "exposure"),
        (
            f"Total Earned Premium ({CURRENCY_SYMBOL})",
            f"{summary.total_earned_premium:,.2f}",
            "INR",
        ),
        ("Total Claim Count", f"{summary.total_claim_count:,}", "count"),
        (
            f"Total Incurred Claims ({CURRENCY_SYMBOL})",
            f"{summary.total_incurred_claims:,.2f}",
            "INR",
        ),
        ("Observed Claim Frequency", f"{summary.claim_frequency:.4f}", "claims/exp"),
        (
            f"Observed Claim Severity ({CURRENCY_SYMBOL})",
            f"{summary.claim_severity:,.2f}",
            "INR",
        ),
        (
            f"Observed Pure Premium ({CURRENCY_SYMBOL})",
            f"{summary.pure_premium:,.2f}",
            "INR/exp",
        ),
        ("Observed Loss Ratio", f"{summary.loss_ratio * 100:.2f}%", "ratio"),
        (
            f"Observed Average Premium ({CURRENCY_SYMBOL})",
            f"{summary.average_premium:,.2f}",
            "INR/exp",
        ),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value", "Unit"])


def build_regional_segmentation_df(df: pd.DataFrame) -> pd.DataFrame:
    """Build regional actuarial segmentation table sorted by total earned premium."""
    seg = segment_portfolio(df, group_by="region")
    return seg.sort_values("total_earned_premium", ascending=False).reset_index(
        drop=True
    )


def build_policy_type_segmentation_df(df: pd.DataFrame) -> pd.DataFrame:
    """Build policy-type actuarial segmentation table sorted by total earned premium."""
    seg = segment_portfolio(df, group_by="policy_type")
    return seg.sort_values("total_earned_premium", ascending=False).reset_index(
        drop=True
    )


def build_model_evaluation_df(modelling_result: ModellingResult) -> pd.DataFrame:
    """Build a structured train vs. holdout evaluation table for both baseline models."""
    ft_tr = modelling_result.freq_train_metrics
    ft_te = modelling_result.freq_test_metrics
    sv_tr = modelling_result.sev_train_metrics
    sv_te = modelling_result.sev_test_metrics
    pp_tr = modelling_result.pure_premium_train_comparison
    pp_te = modelling_result.pure_premium_test_comparison

    rows = [
        {
            "Component": "Frequency (PoissonRegressor)",
            "Split": "Train",
            "Records": ft_tr.policy_count,
            "Weighted MAE": round(ft_tr.weighted_mae, 6),
            "Weighted RMSE": round(ft_tr.weighted_rmse, 6),
            "Deviance": round(ft_tr.mean_poisson_deviance, 6),
            "Observed": round(ft_tr.observed_frequency, 6),
            "Predicted": round(ft_tr.predicted_frequency, 6),
        },
        {
            "Component": "Frequency (PoissonRegressor)",
            "Split": "Holdout",
            "Records": ft_te.policy_count,
            "Weighted MAE": round(ft_te.weighted_mae, 6),
            "Weighted RMSE": round(ft_te.weighted_rmse, 6),
            "Deviance": round(ft_te.mean_poisson_deviance, 6),
            "Observed": round(ft_te.observed_frequency, 6),
            "Predicted": round(ft_te.predicted_frequency, 6),
        },
        {
            "Component": "Severity (GammaRegressor, claims > 0)",
            "Split": "Train",
            "Records": sv_tr.claiming_policy_count,
            "Weighted MAE": round(sv_tr.weighted_mae, 2),
            "Weighted RMSE": round(sv_tr.weighted_rmse, 2),
            "Deviance": round(sv_tr.mean_gamma_deviance, 6),
            "Observed": round(sv_tr.observed_severity, 2),
            "Predicted": round(sv_tr.predicted_severity, 2),
        },
        {
            "Component": "Severity (GammaRegressor, claims > 0)",
            "Split": "Holdout",
            "Records": sv_te.claiming_policy_count,
            "Weighted MAE": round(sv_te.weighted_mae, 2),
            "Weighted RMSE": round(sv_te.weighted_rmse, 2),
            "Deviance": round(sv_te.mean_gamma_deviance, 6),
            "Observed": round(sv_te.observed_severity, 2),
            "Predicted": round(sv_te.predicted_severity, 2),
        },
        {
            "Component": "Combined Pure Premium (INR/exp)",
            "Split": "Train",
            "Records": pp_tr.policy_count,
            "Weighted MAE": None,
            "Weighted RMSE": None,
            "Deviance": None,
            "Observed": round(pp_tr.actual_pure_premium, 2),
            "Predicted": round(pp_tr.predicted_pure_premium, 2),
        },
        {
            "Component": "Combined Pure Premium (INR/exp)",
            "Split": "Holdout",
            "Records": pp_te.policy_count,
            "Weighted MAE": None,
            "Weighted RMSE": None,
            "Deviance": None,
            "Observed": round(pp_te.actual_pure_premium, 2),
            "Predicted": round(pp_te.predicted_pure_premium, 2),
        },
    ]
    return pd.DataFrame(rows)


def build_actual_vs_predicted_df(
    modelling_result: ModellingResult,
    group_by: str = "policy_type",
) -> pd.DataFrame:
    """Compare exposure-weighted actual vs. predicted metrics on the holdout set."""
    holdout = modelling_result.holdout_predictions
    if group_by not in holdout.columns:
        raise ValueError(f"Column '{group_by}' not found in holdout predictions.")

    rows: list[dict] = []
    for key, grp in holdout.groupby(group_by, observed=True, sort=True):
        exp = float(grp["exposure"].sum())
        actual_claims = float(grp["claim_count"].sum())
        actual_incurred = float(grp["incurred_claim_amount"].sum())
        pred_expected_claims = float((grp["predicted_frequency"] * grp["exposure"]).sum())
        pred_expected_loss = float(grp["predicted_expected_loss"].sum())

        actual_freq = actual_claims / exp if exp > 0.0 else 0.0
        pred_freq = pred_expected_claims / exp if exp > 0.0 else 0.0
        actual_pp = actual_incurred / exp if exp > 0.0 else 0.0
        pred_pp = pred_expected_loss / exp if exp > 0.0 else 0.0
        rel_err_pct = ((pred_pp - actual_pp) / actual_pp) * 100.0 if actual_pp > 0.0 else 0.0

        rows.append(
            {
                group_by: key,
                "holdout_policies": len(grp),
                "total_exposure": round(exp, 2),
                "actual_frequency": round(actual_freq, 4),
                "predicted_frequency": round(pred_freq, 4),
                "actual_pure_premium": round(actual_pp, 2),
                "predicted_pure_premium": round(pred_pp, 2),
                "pure_premium_diff_pct": round(rel_err_pct, 2),
            }
        )

    return pd.DataFrame(rows)


def export_dataframe_to_csv(df: pd.DataFrame) -> str:
    """Serialize a DataFrame to a UTF-8 CSV string without index."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    return df.to_csv(index=False)


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a clean GitHub-Flavored Markdown table."""
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [
            "-" if pd.isna(val) else str(val) for val in row.tolist()
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def export_actuarial_markdown_report(
    df: pd.DataFrame,
    modelling_result: ModellingResult | None = None,
) -> str:
    """Generate a comprehensive Markdown actuarial portfolio report."""
    summary_df = build_portfolio_summary_df(df)
    policy_seg = build_policy_type_segmentation_df(df)[
        [
            "policy_type",
            "policy_count",
            "total_exposure",
            "claim_frequency",
            "claim_severity",
            "pure_premium",
            "loss_ratio",
        ]
    ].copy()
    policy_seg["total_exposure"] = policy_seg["total_exposure"].map(lambda x: f"{x:,.2f}")
    policy_seg["claim_frequency"] = policy_seg["claim_frequency"].map(lambda x: f"{x:.4f}")
    policy_seg["claim_severity"] = policy_seg["claim_severity"].map(lambda x: f"{CURRENCY_SYMBOL}{x:,.2f}")
    policy_seg["pure_premium"] = policy_seg["pure_premium"].map(lambda x: f"{CURRENCY_SYMBOL}{x:,.2f}")
    policy_seg["loss_ratio"] = policy_seg["loss_ratio"].map(lambda x: f"{x * 100:.2f}%")

    region_seg = build_regional_segmentation_df(df)[
        [
            "region",
            "policy_count",
            "total_exposure",
            "claim_frequency",
            "claim_severity",
            "pure_premium",
            "loss_ratio",
        ]
    ].copy()
    region_seg["total_exposure"] = region_seg["total_exposure"].map(lambda x: f"{x:,.2f}")
    region_seg["claim_frequency"] = region_seg["claim_frequency"].map(lambda x: f"{x:.4f}")
    region_seg["claim_severity"] = region_seg["claim_severity"].map(lambda x: f"{CURRENCY_SYMBOL}{x:,.2f}")
    region_seg["pure_premium"] = region_seg["pure_premium"].map(lambda x: f"{CURRENCY_SYMBOL}{x:,.2f}")
    region_seg["loss_ratio"] = region_seg["loss_ratio"].map(lambda x: f"{x * 100:.2f}%")

    sections = [
        "# ActuRisk – Actuarial Portfolio & Intelligence Report",
        "",
        f"> **Disclaimer:** {PORTFOLIO_DISCLAIMER}",
        "",
        "## 1. Executive Portfolio Summary",
        "",
        _df_to_markdown_table(summary_df),
        "",
        "## 2. Policy-Type Segmentation",
        "",
        _df_to_markdown_table(policy_seg),
        "",
        "## 3. Regional Segmentation (India)",
        "",
        _df_to_markdown_table(region_seg),
    ]

    if modelling_result is not None:
        eval_df = build_model_evaluation_df(modelling_result)
        avp_df = build_actual_vs_predicted_df(modelling_result, group_by="policy_type")
        sections.extend(
            [
                "",
                "## 4. Exploratory Predictive Modelling Evaluation",
                "",
                f"> **Model Disclaimer:** {MODELLING_DISCLAIMER}",
                "",
                "### 4.1 Train vs. Holdout Metrics",
                "",
                _df_to_markdown_table(eval_df),
                "",
                "### 4.2 Holdout Actual vs. Predicted Pure Premium (by Policy Type)",
                "",
                _df_to_markdown_table(avp_df),
            ]
        )

    sections.extend(
        [
            "",
            "## 5. Methodology & Limitations",
            "",
            "- **Historical Metrics**: Exposure-weighted claim frequency, count-weighted claim severity, pure premium, and incurred loss ratio.",
            "- **Synthetic Data**: 10,000 illustrative Indian non-life policies generated with Poisson frequency and Gamma individual claim severities (`seed = 42`).",
            "- **Limitations**: Single-year cross-sectional view without IBNR triangles, claims inflation, or production tariff validation.",
        ]
    )

    return "\n".join(sections)
