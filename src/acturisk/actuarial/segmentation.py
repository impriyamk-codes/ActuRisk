"""Portfolio segmentation and relativity analysis for observed actuarial experience."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from acturisk.actuarial.metrics import (
    calculate_average_premium,
    calculate_claim_frequency,
    calculate_claim_severity,
    calculate_loss_ratio,
    calculate_pure_premium,
    summarize_portfolio,
)
from acturisk.config import AGE_BINS, AGE_LABELS


def add_age_bands(df: pd.DataFrame, age_col: str = "age") -> pd.DataFrame:
    """Return a copy of df with a categorical 'age_band' column derived from age."""
    if age_col not in df.columns:
        raise ValueError(f"Column '{age_col}' not found in DataFrame.")
    out = df.copy()
    out["age_band"] = pd.cut(
        out[age_col],
        bins=list(AGE_BINS),
        labels=list(AGE_LABELS),
        right=True,
        include_lowest=True,
    ).astype(str)
    return out


def segment_portfolio(
    df: pd.DataFrame,
    group_by: str | Sequence[str],
) -> pd.DataFrame:
    """Aggregate historical observed actuarial metrics and relativities by segment.

    Args:
        df: Validated portfolio DataFrame.
        group_by: Column name or sequence of column names to group by
            (e.g., "policy_type", "region", "age_band", or ["policy_type", "region"]).

    Returns:
        DataFrame with one row per segment containing volume totals, observed
        actuarial metrics, and relativities relative to the overall portfolio.
    """
    if df.empty:
        raise ValueError("Cannot segment an empty portfolio DataFrame.")

    group_cols = [group_by] if isinstance(group_by, str) else list(group_by)
    if not group_cols:
        raise ValueError("group_by must contain at least one column name.")

    work = df
    if "age_band" in group_cols and "age_band" not in work.columns:
        work = add_age_bands(work)

    missing_cols = [col for col in group_cols if col not in work.columns]
    if missing_cols:
        raise ValueError(
            f"Grouping column(s) not found in DataFrame: {', '.join(missing_cols)}"
        )

    portfolio = summarize_portfolio(work)

    rows: list[dict] = []
    for keys, grp in work.groupby(group_cols, observed=True, sort=True):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        row: dict = dict(zip(group_cols, key_tuple))

        exp = grp["exposure"]
        prem = grp["earned_premium"]
        claims = grp["claim_count"]
        incurred = grp["incurred_claim_amount"]

        freq = calculate_claim_frequency(claims, exp)
        sev = calculate_claim_severity(incurred, claims)
        pp = calculate_pure_premium(incurred, exp)
        lr = calculate_loss_ratio(incurred, prem)
        avg_prem = calculate_average_premium(prem, exp)

        tot_exp = float(exp.sum())
        row.update(
            {
                "policy_count": len(grp),
                "total_exposure": tot_exp,
                "exposure_share": (
                    tot_exp / portfolio.total_exposure
                    if portfolio.total_exposure > 0.0
                    else 0.0
                ),
                "total_earned_premium": float(prem.sum()),
                "total_claim_count": int(claims.sum()),
                "total_incurred_claims": float(incurred.sum()),
                "claim_frequency": freq,
                "claim_severity": sev,
                "pure_premium": pp,
                "loss_ratio": lr,
                "average_premium": avg_prem,
                "frequency_relativity": (
                    freq / portfolio.claim_frequency
                    if portfolio.claim_frequency > 0.0
                    else 0.0
                ),
                "severity_relativity": (
                    sev / portfolio.claim_severity
                    if portfolio.claim_severity > 0.0
                    else 0.0
                ),
                "pure_premium_relativity": (
                    pp / portfolio.pure_premium
                    if portfolio.pure_premium > 0.0
                    else 0.0
                ),
                "loss_ratio_relativity": (
                    lr / portfolio.loss_ratio
                    if portfolio.loss_ratio > 0.0
                    else 0.0
                ),
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)
