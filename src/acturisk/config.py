"""Centralized configuration, actuarial assumptions, and constants for ActuRisk.

All synthetic data generation parameters, validation bounds, and default pricing
assumptions live here so that assumptions are explicit, auditable, and easy to
calibrate without modifying calculation logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

# ---------------------------------------------------------------------------
# Reproducibility & Portfolio Metadata
# ---------------------------------------------------------------------------
RANDOM_SEED: Final[int] = 42
DEFAULT_NUM_POLICIES: Final[int] = 10_000

CURRENCY_CODE: Final[str] = "INR"
CURRENCY_SYMBOL: Final[str] = "₹"

PORTFOLIO_DISCLAIMER: Final[str] = (
    "Illustrative Synthetic Portfolio: All policy and claims records are "
    "synthetically generated using a reproducible seed (42) to represent an "
    "illustrative Indian non-life insurance portfolio in INR (₹). "
    "This dataset does not represent actual insurer experience."
)

# ---------------------------------------------------------------------------
# Schema & Validation Bounds
# ---------------------------------------------------------------------------
REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "policy_id",
    "age",
    "region",
    "policy_type",
    "exposure",
    "earned_premium",
    "claim_count",
    "incurred_claim_amount",
)

NUMERIC_COLUMNS: Final[tuple[str, ...]] = (
    "age",
    "exposure",
    "earned_premium",
    "claim_count",
    "incurred_claim_amount",
)

CATEGORICAL_COLUMNS: Final[tuple[str, ...]] = (
    "policy_id",
    "region",
    "policy_type",
)

AGE_MIN: Final[int] = 18
AGE_MAX: Final[int] = 80
EXPOSURE_MIN: Final[float] = 0.0  # Strictly > 0.0 required for earned exposure
EXPOSURE_MAX: Final[float] = 1.0

AGE_BINS: Final[tuple[int, ...]] = (17, 25, 35, 50, 65, 100)
AGE_LABELS: Final[tuple[str, ...]] = ("18-25", "26-35", "36-50", "51-65", "66+")

# ---------------------------------------------------------------------------
# Indian Non-Life Portfolio Dimensions
# ---------------------------------------------------------------------------
INDIAN_REGIONS: Final[tuple[str, ...]] = (
    "Maharashtra",
    "Karnataka",
    "Delhi NCR",
    "Tamil Nadu",
    "Gujarat",
    "West Bengal",
)

REGION_PORTFOLIO_WEIGHTS: Final[dict[str, float]] = {
    "Maharashtra": 0.25,
    "Karnataka": 0.18,
    "Delhi NCR": 0.20,
    "Tamil Nadu": 0.15,
    "Gujarat": 0.12,
    "West Bengal": 0.10,
}

POLICY_TYPES: Final[tuple[str, ...]] = (
    "Motor",
    "Health",
    "Home",
    "Commercial",
)

POLICY_TYPE_WEIGHTS: Final[dict[str, float]] = {
    "Motor": 0.42,
    "Health": 0.30,
    "Home": 0.16,
    "Commercial": 0.12,
}

# ---------------------------------------------------------------------------
# Synthetic Frequency-Severity Assumptions (INR ₹)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PolicyLineParams:
    """Base frequency and Gamma severity parameters for a line of business.

    Attributes:
        base_frequency: Expected annualized claim frequency (claims / exposure-year).
        base_severity_inr: Expected mean severity per claim in INR (₹).
        gamma_shape: Shape parameter (alpha) for Gamma claim severity distribution.
            Scale parameter is computed dynamically as mean_severity / gamma_shape.
    """

    base_frequency: float
    base_severity_inr: float
    gamma_shape: float


POLICY_LINE_PARAMS: Final[dict[str, PolicyLineParams]] = {
    "Motor": PolicyLineParams(
        base_frequency=0.14,
        base_severity_inr=42_000.0,
        gamma_shape=2.2,
    ),
    "Health": PolicyLineParams(
        base_frequency=0.18,
        base_severity_inr=58_000.0,
        gamma_shape=1.8,
    ),
    "Home": PolicyLineParams(
        base_frequency=0.06,
        base_severity_inr=75_000.0,
        gamma_shape=1.6,
    ),
    "Commercial": PolicyLineParams(
        base_frequency=0.11,
        base_severity_inr=135_000.0,
        gamma_shape=1.5,
    ),
}

# Regional risk relativities (multiplicative adjustments to base frequency/severity)
REGION_FREQUENCY_RELATIVITIES: Final[dict[str, float]] = {
    "Maharashtra": 1.08,
    "Karnataka": 0.96,
    "Delhi NCR": 1.15,
    "Tamil Nadu": 0.94,
    "Gujarat": 0.90,
    "West Bengal": 1.02,
}

REGION_SEVERITY_RELATIVITIES: Final[dict[str, float]] = {
    "Maharashtra": 1.10,
    "Karnataka": 1.02,
    "Delhi NCR": 1.12,
    "Tamil Nadu": 0.95,
    "Gujarat": 0.92,
    "West Bengal": 0.90,
}

# Age-band risk relativities (multiplicative adjustments)
AGE_BAND_FREQUENCY_RELATIVITIES: Final[dict[str, float]] = {
    "18-25": 1.25,
    "26-35": 1.02,
    "36-50": 0.92,
    "51-65": 1.00,
    "66+": 1.18,
}

AGE_BAND_SEVERITY_RELATIVITIES: Final[dict[str, float]] = {
    "18-25": 0.95,
    "26-35": 0.96,
    "36-50": 1.00,
    "51-65": 1.08,
    "66+": 1.18,
}

# ---------------------------------------------------------------------------
# Prospective Pricing & Loss-Ratio Calibration Assumptions
# ---------------------------------------------------------------------------
# The expected portfolio loss ratio emerges from these structural assumptions:
#   Technical Premium = Pure Premium * (1 + RISK_MARGIN)
#   Gross Premium     = Technical Premium / (1 - EXPENSE_LOADING - PROFIT_LOADING)
# Implied theoretical expected loss ratio = (1 - 0.22 - 0.06) / 1.05 ≈ 68.57%
DEFAULT_EXPENSE_LOADING: Final[float] = 0.22
DEFAULT_PROFIT_LOADING: Final[float] = 0.06
DEFAULT_RISK_MARGIN: Final[float] = 0.05

# Market cycle / underwriting noise std dev applied to synthetic earned premiums
# (lognormal noise around 1.0 to create realistic profitable/unprofitable segments)
PREMIUM_UNDERWRITING_NOISE_SIGMA: Final[float] = 0.12

# ---------------------------------------------------------------------------
# UI Theme Palette (Dark Navy & Slate with Deep-Red Accents)
# ---------------------------------------------------------------------------
THEME_PALETTE: Final[dict[str, str]] = {
    "bg_primary": "#0B101C",
    "bg_secondary": "#111827",
    "bg_card": "#151D30",
    "border": "#263247",
    "text_primary": "#E6EDF7",
    "text_secondary": "#AAB4C5",
    "accent_primary": "#C62828",
    "accent_hover": "#EF5350",
    "accent_soft": "#3A1C28",
    "positive": "#10B981",
    "warning": "#F59E0B",
    "negative": "#EF5350",
}
