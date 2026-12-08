"""Historical observed actuarial metrics for non-life insurance portfolios.

All functions in this module compute backward-looking (observed) portfolio
experience using exposure-weighted and count-weighted aggregations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

ArrayLike = pd.Series | np.ndarray | Sequence[float] | Sequence[int]


def _to_validated_array(
    values: ArrayLike,
    name: str,
    allow_negative: bool = False,
) -> np.ndarray:
    """Convert array-like input to a finite 1D float64 NumPy array."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"'{name}' must be 1-dimensional, got {arr.ndim}D.")
    if arr.size == 0:
        raise ValueError(f"'{name}' must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"'{name}' contains NaN or infinite values.")
    if not allow_negative and np.any(arr < 0.0):
        raise ValueError(f"'{name}' must not contain negative values.")
    return arr


def _validate_pair(
    numerator: ArrayLike,
    denominator: ArrayLike,
    num_name: str,
    den_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate two aligned 1D non-negative arrays of equal length."""
    num_arr = _to_validated_array(numerator, num_name, allow_negative=False)
    den_arr = _to_validated_array(denominator, den_name, allow_negative=False)
    if num_arr.size != den_arr.size:
        raise ValueError(
            f"Length mismatch: '{num_name}' ({num_arr.size}) != '{den_name}' ({den_arr.size})."
        )
    return num_arr, den_arr


def calculate_claim_frequency(
    claim_count: ArrayLike,
    exposure: ArrayLike,
) -> float:
    """Calculate observed claim frequency (claims per unit of exposure).

    Formula:
        Claim Frequency = sum(claim_count) / sum(exposure)

    Returns 0.0 safely if total exposure is 0.0.
    """
    claims_arr, exp_arr = _validate_pair(
        claim_count, exposure, "claim_count", "exposure"
    )
    total_exposure = float(np.sum(exp_arr))
    if total_exposure == 0.0:
        return 0.0
    return float(np.sum(claims_arr) / total_exposure)


def calculate_claim_severity(
    incurred_claim_amount: ArrayLike,
    claim_count: ArrayLike,
) -> float:
    """Calculate observed claim severity (average incurred cost per claim).

    Formula:
        Claim Severity = sum(incurred_claim_amount) / sum(claim_count)

    Returns 0.0 safely if total claim_count is 0.
    """
    incurred_arr, claims_arr = _validate_pair(
        incurred_claim_amount, claim_count, "incurred_claim_amount", "claim_count"
    )
    total_claims = float(np.sum(claims_arr))
    if total_claims == 0.0:
        return 0.0
    return float(np.sum(incurred_arr) / total_claims)


def calculate_pure_premium(
    incurred_claim_amount: ArrayLike,
    exposure: ArrayLike,
) -> float:
    """Calculate observed pure premium / loss cost per unit of exposure.

    Formula:
        Pure Premium = sum(incurred_claim_amount) / sum(exposure)
                     = Claim Frequency * Claim Severity (when total claims > 0)

    Returns 0.0 safely if total exposure is 0.0.
    """
    incurred_arr, exp_arr = _validate_pair(
        incurred_claim_amount, exposure, "incurred_claim_amount", "exposure"
    )
    total_exposure = float(np.sum(exp_arr))
    if total_exposure == 0.0:
        return 0.0
    return float(np.sum(incurred_arr) / total_exposure)


def calculate_loss_ratio(
    incurred_claim_amount: ArrayLike,
    earned_premium: ArrayLike,
) -> float:
    """Calculate observed incurred loss ratio as a decimal ratio (e.g., 0.71 = 71%).

    Formula:
        Loss Ratio = sum(incurred_claim_amount) / sum(earned_premium)

    Returns 0.0 safely if total earned_premium is 0.0.
    """
    incurred_arr, prem_arr = _validate_pair(
        incurred_claim_amount, earned_premium, "incurred_claim_amount", "earned_premium"
    )
    total_premium = float(np.sum(prem_arr))
    if total_premium == 0.0:
        return 0.0
    return float(np.sum(incurred_arr) / total_premium)


def calculate_average_premium(
    earned_premium: ArrayLike,
    exposure: ArrayLike,
) -> float:
    """Calculate observed average earned premium per unit of exposure.

    Formula:
        Average Premium = sum(earned_premium) / sum(exposure)

    Returns 0.0 safely if total exposure is 0.0.
    """
    prem_arr, exp_arr = _validate_pair(
        earned_premium, exposure, "earned_premium", "exposure"
    )
    total_exposure = float(np.sum(exp_arr))
    if total_exposure == 0.0:
        return 0.0
    return float(np.sum(prem_arr) / total_exposure)


@dataclass(frozen=True)
class PortfolioSummary:
    """Aggregated historical observed metrics for an insurance portfolio."""

    policy_count: int
    claiming_policy_count: int
    claim_incidence_rate: float
    total_exposure: float
    total_earned_premium: float
    total_claim_count: int
    total_incurred_claims: float
    claim_frequency: float
    claim_severity: float
    pure_premium: float
    loss_ratio: float
    average_premium: float


def summarize_portfolio(df: pd.DataFrame) -> PortfolioSummary:
    """Compute a full historical observed summary for a validated portfolio DataFrame."""
    required = {
        "exposure",
        "earned_premium",
        "claim_count",
        "incurred_claim_amount",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for summary: {sorted(missing)}")
    if df.empty:
        raise ValueError("Cannot summarize an empty portfolio DataFrame.")

    exposure = df["exposure"]
    earned_premium = df["earned_premium"]
    claim_count = df["claim_count"]
    incurred = df["incurred_claim_amount"]

    policy_count = len(df)
    claiming_policy_count = int((claim_count > 0).sum())

    return PortfolioSummary(
        policy_count=policy_count,
        claiming_policy_count=claiming_policy_count,
        claim_incidence_rate=claiming_policy_count / policy_count,
        total_exposure=float(exposure.sum()),
        total_earned_premium=float(earned_premium.sum()),
        total_claim_count=int(claim_count.sum()),
        total_incurred_claims=float(incurred.sum()),
        claim_frequency=calculate_claim_frequency(claim_count, exposure),
        claim_severity=calculate_claim_severity(incurred, claim_count),
        pure_premium=calculate_pure_premium(incurred, exposure),
        loss_ratio=calculate_loss_ratio(incurred, earned_premium),
        average_premium=calculate_average_premium(earned_premium, exposure),
    )
