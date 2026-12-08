"""Unit tests for the synthetic Indian non-life portfolio generator."""

from __future__ import annotations

import pandas as pd
import pytest

from acturisk.config import (
    AGE_MAX,
    AGE_MIN,
    DEFAULT_NUM_POLICIES,
    INDIAN_REGIONS,
    POLICY_TYPES,
    RANDOM_SEED,
    REQUIRED_COLUMNS,
)
from acturisk.data.generator import generate_synthetic_portfolio


def test_reproducibility_with_same_seed() -> None:
    """Identical seeds must produce byte-for-byte identical DataFrames."""
    df_a = generate_synthetic_portfolio(num_policies=1_000, seed=RANDOM_SEED)
    df_b = generate_synthetic_portfolio(num_policies=1_000, seed=RANDOM_SEED)
    pd.testing.assert_frame_equal(df_a, df_b)


def test_different_seeds_produce_different_data() -> None:
    """Different random seeds must produce distinct portfolios."""
    df_a = generate_synthetic_portfolio(num_policies=500, seed=42)
    df_b = generate_synthetic_portfolio(num_policies=500, seed=99)
    assert not df_a["earned_premium"].equals(df_b["earned_premium"])


def test_default_portfolio_shape_and_schema() -> None:
    """Default generation creates 10,000 policies with exact required schema."""
    df = generate_synthetic_portfolio()
    assert len(df) == DEFAULT_NUM_POLICIES
    assert tuple(df.columns) == REQUIRED_COLUMNS
    assert df["policy_id"].is_unique
    assert not df.isna().any().any()


def test_indian_localization_and_domain_bounds() -> None:
    """Regions, policy types, ages, exposures, and premiums respect domain bounds."""
    df = generate_synthetic_portfolio(num_policies=2_000, seed=RANDOM_SEED)

    assert set(df["region"].unique()).issubset(set(INDIAN_REGIONS))
    assert set(df["policy_type"].unique()).issubset(set(POLICY_TYPES))
    assert df["age"].between(AGE_MIN, AGE_MAX).all()
    assert (df["exposure"] > 0.0).all()
    assert (df["exposure"] <= 1.0).all()
    assert (df["earned_premium"] > 0.0).all()
    assert (df["claim_count"] >= 0).all()
    assert (df["incurred_claim_amount"] >= 0.0).all()


def test_zero_claims_always_have_zero_incurred_amount() -> None:
    """Policies with claim_count == 0 must strictly have incurred_claim_amount == 0.0."""
    df = generate_synthetic_portfolio(num_policies=5_000, seed=RANDOM_SEED)
    zero_claims = df[df["claim_count"] == 0]
    positive_claims = df[df["claim_count"] > 0]

    assert len(zero_claims) > 0
    assert len(positive_claims) > 0
    assert (zero_claims["incurred_claim_amount"] == 0.0).all()
    assert (positive_claims["incurred_claim_amount"] > 0.0).all()


def test_loss_ratio_responds_to_pricing_assumptions() -> None:
    """Higher expense/profit loadings increase earned premium and lower loss ratio."""
    df_base = generate_synthetic_portfolio(
        num_policies=5_000,
        seed=RANDOM_SEED,
        expense_loading=0.22,
        profit_loading=0.06,
        risk_margin=0.05,
    )
    df_high_loading = generate_synthetic_portfolio(
        num_policies=5_000,
        seed=RANDOM_SEED,
        expense_loading=0.32,
        profit_loading=0.10,
        risk_margin=0.05,
    )

    lr_base = df_base["incurred_claim_amount"].sum() / df_base["earned_premium"].sum()
    lr_high = (
        df_high_loading["incurred_claim_amount"].sum()
        / df_high_loading["earned_premium"].sum()
    )

    assert 0.50 < lr_base < 0.90
    assert lr_high < lr_base


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_policies": 0},
        {"num_policies": -100},
        {"risk_margin": -0.05},
        {"expense_loading": -0.10},
        {"profit_loading": -0.05},
        {"expense_loading": 0.70, "profit_loading": 0.30},
        {"expense_loading": 0.80, "profit_loading": 0.25},
    ],
)
def test_invalid_generator_parameters_raise_value_error(kwargs: dict) -> None:
    """Invalid generator configuration parameters must raise ValueError."""
    with pytest.raises(ValueError):
        generate_synthetic_portfolio(**kwargs)
