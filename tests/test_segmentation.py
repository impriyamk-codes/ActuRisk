"""Unit tests for portfolio segmentation and relativity analysis."""

from __future__ import annotations

import pandas as pd
import pytest

from acturisk.actuarial.metrics import summarize_portfolio
from acturisk.actuarial.segmentation import add_age_bands, segment_portfolio
from acturisk.data.generator import generate_synthetic_portfolio


def test_segment_by_policy_type_reconciles_with_portfolio() -> None:
    """Segment totals and weighted averages must reconcile with portfolio totals."""
    df = generate_synthetic_portfolio(num_policies=2_000, seed=42)
    portfolio = summarize_portfolio(df)
    seg = segment_portfolio(df, group_by="policy_type")

    assert len(seg) == 4
    assert seg["policy_count"].sum() == portfolio.policy_count
    assert seg["total_exposure"].sum() == pytest.approx(portfolio.total_exposure)
    assert seg["exposure_share"].sum() == pytest.approx(1.0)
    assert seg["total_earned_premium"].sum() == pytest.approx(
        portfolio.total_earned_premium
    )
    assert seg["total_claim_count"].sum() == portfolio.total_claim_count
    assert seg["total_incurred_claims"].sum() == pytest.approx(
        portfolio.total_incurred_claims
    )

    # Exposure-weighted pure premium across segments equals portfolio pure premium
    weighted_pp = (
        seg["pure_premium"] * seg["total_exposure"]
    ).sum() / seg["total_exposure"].sum()
    assert weighted_pp == pytest.approx(portfolio.pure_premium)

    # Premium-weighted loss ratio across segments equals portfolio loss ratio
    weighted_lr = (
        seg["loss_ratio"] * seg["total_earned_premium"]
    ).sum() / seg["total_earned_premium"].sum()
    assert weighted_lr == pytest.approx(portfolio.loss_ratio)


def test_segment_by_age_band_and_multi_dimension() -> None:
    """age_band is auto-derived when requested and multi-column grouping works."""
    df = generate_synthetic_portfolio(num_policies=1_000, seed=42)

    seg_age = segment_portfolio(df, group_by="age_band")
    assert "age_band" in seg_age.columns
    assert seg_age["exposure_share"].sum() == pytest.approx(1.0)

    seg_multi = segment_portfolio(df, group_by=["policy_type", "region"])
    assert {"policy_type", "region"}.issubset(seg_multi.columns)
    assert seg_multi["policy_count"].sum() == 1_000


def test_add_age_bands_and_invalid_segmentation_inputs() -> None:
    """Invalid inputs to add_age_bands and segment_portfolio raise ValueError."""
    df = generate_synthetic_portfolio(num_policies=100, seed=42)
    with_bands = add_age_bands(df)
    assert "age_band" in with_bands.columns

    with pytest.raises(ValueError, match="not found"):
        add_age_bands(df.drop(columns=["age"]))

    with pytest.raises(ValueError, match="empty"):
        segment_portfolio(df.iloc[0:0], group_by="region")

    with pytest.raises(ValueError, match="at least one column"):
        segment_portfolio(df, group_by=[])

    with pytest.raises(ValueError, match="not found"):
        segment_portfolio(df, group_by="non_existent_col")
