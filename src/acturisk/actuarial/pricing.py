"""Prospective actuarial pricing calculations (forward-looking premium build-up).

Clearly separated from historical observed metrics in metrics.py. Prospective
pricing takes forward-looking expected frequency, expected severity, and
configurable loading assumptions to compute Pure, Technical, and Gross Premiums.
"""

from __future__ import annotations

from dataclasses import dataclass

from acturisk.config import (
    DEFAULT_EXPENSE_LOADING,
    DEFAULT_PROFIT_LOADING,
    DEFAULT_RISK_MARGIN,
)


def _validate_non_negative(value: float, name: str) -> float:
    """Ensure a numeric input is finite and non-negative."""
    val = float(value)
    if not (val >= 0.0) or val == float("inf"):
        raise ValueError(f"'{name}' must be finite and >= 0.0, got {value}.")
    return val


@dataclass(frozen=True)
class PricingAssumptions:
    """Configurable prospective pricing assumptions.

    Attributes:
        expense_loading: Acquisition and administrative expense ratio as a
            fraction of gross premium (e.g., 0.22 for 22%).
        profit_loading: Target underwriting profit margin as a fraction of
            gross premium (e.g., 0.06 for 6%).
        risk_margin: Contingency / volatility margin applied multiplicatively
            to pure premium (e.g., 0.05 for 5%).
        exposure: Policy exposure period in policy-years (must be > 0.0).
    """

    expense_loading: float = DEFAULT_EXPENSE_LOADING
    profit_loading: float = DEFAULT_PROFIT_LOADING
    risk_margin: float = DEFAULT_RISK_MARGIN
    exposure: float = 1.0

    def __post_init__(self) -> None:
        _validate_non_negative(self.expense_loading, "expense_loading")
        _validate_non_negative(self.profit_loading, "profit_loading")
        _validate_non_negative(self.risk_margin, "risk_margin")
        if self.expense_loading + self.profit_loading >= 1.0:
            raise ValueError(
                "expense_loading + profit_loading must be strictly < 1.0 "
                f"(got {self.expense_loading + self.profit_loading:.4f})."
            )
        if not (self.exposure > 0.0) or self.exposure == float("inf"):
            raise ValueError(
                f"'exposure' must be finite and > 0.0, got {self.exposure}."
            )


@dataclass(frozen=True)
class PremiumQuote:
    """Full prospective premium decomposition in INR (₹)."""

    expected_frequency: float
    expected_severity: float
    exposure: float
    pure_premium: float
    risk_load_amount: float
    technical_premium: float
    expense_load_amount: float
    profit_load_amount: float
    gross_premium: float
    implied_target_loss_ratio: float
    expense_loading: float = DEFAULT_EXPENSE_LOADING
    profit_loading: float = DEFAULT_PROFIT_LOADING
    risk_margin: float = DEFAULT_RISK_MARGIN


def calculate_prospective_pure_premium(
    expected_frequency: float,
    expected_severity: float,
    exposure: float = 1.0,
) -> float:
    """Calculate prospective pure premium (expected loss cost) for given exposure.

    Formula:
        Pure Premium = Expected Frequency * Expected Severity * Exposure
    """
    freq = _validate_non_negative(expected_frequency, "expected_frequency")
    sev = _validate_non_negative(expected_severity, "expected_severity")
    exp = float(exposure)
    if not (exp > 0.0) or exp == float("inf"):
        raise ValueError(f"'exposure' must be finite and > 0.0, got {exposure}.")
    return float(freq * sev * exp)


def calculate_technical_premium(
    pure_premium: float,
    risk_margin: float = DEFAULT_RISK_MARGIN,
) -> float:
    """Calculate technical (risk-adjusted) premium.

    Formula:
        Technical Premium = Pure Premium * (1 + Risk Margin)
    """
    pp = _validate_non_negative(pure_premium, "pure_premium")
    rm = _validate_non_negative(risk_margin, "risk_margin")
    return float(pp * (1.0 + rm))


def calculate_gross_premium(
    technical_premium: float,
    expense_loading: float = DEFAULT_EXPENSE_LOADING,
    profit_loading: float = DEFAULT_PROFIT_LOADING,
) -> float:
    """Calculate gross (office/charged) premium from technical premium.

    Formula:
        Gross Premium = Technical Premium / (1 - Expense Loading - Profit Loading)
    """
    tp = _validate_non_negative(technical_premium, "technical_premium")
    exp_load = _validate_non_negative(expense_loading, "expense_loading")
    prof_load = _validate_non_negative(profit_loading, "profit_loading")
    if exp_load + prof_load >= 1.0:
        raise ValueError(
            "expense_loading + profit_loading must be strictly < 1.0 "
            f"(got {exp_load + prof_load:.4f})."
        )
    return float(tp / (1.0 - exp_load - prof_load))


def price_policy(
    expected_frequency: float,
    expected_severity: float,
    assumptions: PricingAssumptions | None = None,
) -> PremiumQuote:
    """Compute a complete prospective premium quote and cost breakdown.

    Args:
        expected_frequency: Expected annualized claim frequency (>= 0).
        expected_severity: Expected cost per claim in INR (>= 0).
        assumptions: Configurable PricingAssumptions; uses defaults if None.

    Returns:
        PremiumQuote with pure, technical, gross premiums and load components.
    """
    cfg = assumptions if assumptions is not None else PricingAssumptions()

    pure_prem = calculate_prospective_pure_premium(
        expected_frequency=expected_frequency,
        expected_severity=expected_severity,
        exposure=cfg.exposure,
    )
    tech_prem = calculate_technical_premium(
        pure_premium=pure_prem,
        risk_margin=cfg.risk_margin,
    )
    gross_prem = calculate_gross_premium(
        technical_premium=tech_prem,
        expense_loading=cfg.expense_loading,
        profit_loading=cfg.profit_loading,
    )

    risk_load = tech_prem - pure_prem
    expense_load = gross_prem * cfg.expense_loading
    profit_load = gross_prem * cfg.profit_loading
    implied_lr = pure_prem / gross_prem if gross_prem > 0.0 else 0.0

    return PremiumQuote(
        expected_frequency=float(expected_frequency),
        expected_severity=float(expected_severity),
        exposure=cfg.exposure,
        pure_premium=pure_prem,
        risk_load_amount=risk_load,
        technical_premium=tech_prem,
        expense_load_amount=expense_load,
        profit_load_amount=profit_load,
        gross_premium=gross_prem,
        implied_target_loss_ratio=implied_lr,
        expense_loading=cfg.expense_loading,
        profit_loading=cfg.profit_loading,
        risk_margin=cfg.risk_margin,
    )
