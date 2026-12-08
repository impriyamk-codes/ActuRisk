"""Unit tests for prospective actuarial pricing calculations."""

from __future__ import annotations

import pytest

from acturisk.actuarial.pricing import (
    PricingAssumptions,
    calculate_gross_premium,
    calculate_prospective_pure_premium,
    calculate_technical_premium,
    price_policy,
)


def test_price_policy_hand_verified_breakdown() -> None:
    """Verify pure, technical, gross premiums and cost decomposition identity."""
    assumptions = PricingAssumptions(
        expense_loading=0.22,
        profit_loading=0.06,
        risk_margin=0.05,
        exposure=1.0,
    )
    quote = price_policy(
        expected_frequency=0.15,
        expected_severity=50_000.0,
        assumptions=assumptions,
    )

    assert quote.pure_premium == pytest.approx(7_500.0)
    assert quote.risk_load_amount == pytest.approx(375.0)
    assert quote.technical_premium == pytest.approx(7_875.0)
    assert quote.gross_premium == pytest.approx(10_937.50)
    assert quote.expense_load_amount == pytest.approx(10_937.50 * 0.22)
    assert quote.profit_load_amount == pytest.approx(10_937.50 * 0.06)
    assert quote.implied_target_loss_ratio == pytest.approx(7_500.0 / 10_937.50)

    # Full decomposition identity: Pure + Risk + Expense + Profit == Gross
    reconstructed_gross = (
        quote.pure_premium
        + quote.risk_load_amount
        + quote.expense_load_amount
        + quote.profit_load_amount
    )
    assert reconstructed_gross == pytest.approx(quote.gross_premium)


def test_exposure_scaling_and_zero_risk_edge_case() -> None:
    """Half-year exposure halves premiums; zero frequency yields 0.0 premiums."""
    full_year = price_policy(
        expected_frequency=0.10,
        expected_severity=40_000.0,
        assumptions=PricingAssumptions(exposure=1.0),
    )
    half_year = price_policy(
        expected_frequency=0.10,
        expected_severity=40_000.0,
        assumptions=PricingAssumptions(exposure=0.5),
    )
    assert half_year.pure_premium == pytest.approx(full_year.pure_premium * 0.5)
    assert half_year.gross_premium == pytest.approx(full_year.gross_premium * 0.5)

    zero_quote = price_policy(expected_frequency=0.0, expected_severity=40_000.0)
    assert zero_quote.pure_premium == 0.0
    assert zero_quote.technical_premium == 0.0
    assert zero_quote.gross_premium == 0.0
    assert zero_quote.implied_target_loss_ratio == 0.0


def test_configurable_loading_sensitivity() -> None:
    """Higher expense, profit, or risk loadings must increase the quoted gross premium."""
    base = price_policy(0.12, 60_000.0, PricingAssumptions(expense_loading=0.20, profit_loading=0.06))
    higher_exp = price_policy(0.12, 60_000.0, PricingAssumptions(expense_loading=0.30, profit_loading=0.06))
    higher_prof = price_policy(0.12, 60_000.0, PricingAssumptions(expense_loading=0.20, profit_loading=0.12))
    assert higher_exp.gross_premium > base.gross_premium
    assert higher_prof.gross_premium > base.gross_premium


def test_exact_22_expense_6_profit_5_risk_example() -> None:
    """Verify exact 22% expense, 6% profit, 5% risk margin for pure premium 15,291.95."""
    assumptions = PricingAssumptions(
        expense_loading=0.22,
        profit_loading=0.06,
        risk_margin=0.05,
        exposure=1.0,
    )
    quote = price_policy(
        expected_frequency=1.0,
        expected_severity=15_291.95,
        assumptions=assumptions,
    )
    assert quote.pure_premium == pytest.approx(15_291.95, abs=0.01)
    assert quote.risk_load_amount == pytest.approx(764.60, abs=0.01)
    assert quote.technical_premium == pytest.approx(16_056.55, abs=0.01)
    assert quote.gross_premium == pytest.approx(22_300.76, abs=0.01)
    assert quote.expense_loading == pytest.approx(0.22)
    assert quote.profit_loading == pytest.approx(0.06)
    assert quote.risk_margin == pytest.approx(0.05)


def test_loading_boundary_below_100_percent() -> None:
    """Expense + profit = 99% succeeds; >= 100% raises ValueError."""
    valid = PricingAssumptions(expense_loading=0.60, profit_loading=0.39)
    q = price_policy(0.10, 10_000.0, valid)
    assert q.gross_premium > q.technical_premium

    with pytest.raises(ValueError):
        PricingAssumptions(expense_loading=0.60, profit_loading=0.40)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"expense_loading": -0.01},
        {"profit_loading": -0.05},
        {"risk_margin": -0.10},
        {"expense_loading": 0.70, "profit_loading": 0.30},
        {"expense_loading": 0.80, "profit_loading": 0.25},
        {"exposure": 0.0},
        {"exposure": -0.5},
        {"exposure": float("inf")},
    ],
)
def test_invalid_pricing_assumptions_raise_value_error(kwargs: dict) -> None:
    """Invalid pricing assumptions must raise ValueError."""
    with pytest.raises(ValueError):
        PricingAssumptions(**kwargs)


def test_invalid_pricing_function_inputs_raise() -> None:
    """Negative or invalid inputs to standalone pricing functions raise ValueError."""
    with pytest.raises(ValueError):
        calculate_prospective_pure_premium(-0.1, 50_000.0)
    with pytest.raises(ValueError):
        calculate_prospective_pure_premium(0.1, -50_000.0)
    with pytest.raises(ValueError):
        calculate_prospective_pure_premium(0.1, 50_000.0, exposure=0.0)
    with pytest.raises(ValueError):
        calculate_technical_premium(-100.0)
    with pytest.raises(ValueError):
        calculate_gross_premium(1000.0, expense_loading=0.6, profit_loading=0.4)
