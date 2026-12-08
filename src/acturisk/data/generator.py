"""Reproducible synthetic Indian non-life insurance portfolio generator.

Generates an illustrative portfolio of ~10,000 policies in INR (₹) using a
Poisson frequency and Gamma individual-claim severity process.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from acturisk.config import (
    AGE_BAND_FREQUENCY_RELATIVITIES,
    AGE_BAND_SEVERITY_RELATIVITIES,
    AGE_BINS,
    AGE_LABELS,
    AGE_MAX,
    AGE_MIN,
    DEFAULT_EXPENSE_LOADING,
    DEFAULT_NUM_POLICIES,
    DEFAULT_PROFIT_LOADING,
    DEFAULT_RISK_MARGIN,
    INDIAN_REGIONS,
    POLICY_LINE_PARAMS,
    POLICY_TYPE_WEIGHTS,
    POLICY_TYPES,
    PREMIUM_UNDERWRITING_NOISE_SIGMA,
    RANDOM_SEED,
    REGION_FREQUENCY_RELATIVITIES,
    REGION_PORTFOLIO_WEIGHTS,
    REGION_SEVERITY_RELATIVITIES,
)


def _validate_generator_inputs(
    num_policies: int,
    expense_loading: float,
    profit_loading: float,
    risk_margin: float,
) -> None:
    """Validate configuration parameters passed to the portfolio generator."""
    if num_policies <= 0:
        raise ValueError(f"num_policies must be positive, got {num_policies}.")
    if risk_margin < 0.0:
        raise ValueError(f"risk_margin must be non-negative, got {risk_margin}.")
    if expense_loading < 0.0 or profit_loading < 0.0:
        raise ValueError("expense_loading and profit_loading must be non-negative.")
    if expense_loading + profit_loading >= 1.0:
        raise ValueError(
            "expense_loading + profit_loading must be strictly less than 1.0 "
            f"(got {expense_loading + profit_loading:.4f})."
        )


def _map_age_bands(ages: np.ndarray) -> pd.Series:
    """Map integer ages to configured categorical age bands."""
    return pd.cut(
        ages,
        bins=list(AGE_BINS),
        labels=list(AGE_LABELS),
        right=True,
        include_lowest=True,
    )


def generate_synthetic_portfolio(
    num_policies: int = DEFAULT_NUM_POLICIES,
    seed: int = RANDOM_SEED,
    expense_loading: float = DEFAULT_EXPENSE_LOADING,
    profit_loading: float = DEFAULT_PROFIT_LOADING,
    risk_margin: float = DEFAULT_RISK_MARGIN,
) -> pd.DataFrame:
    """Generate a reproducible synthetic Indian non-life insurance portfolio.

    Methodology:
        1. Sample policyholder age, Indian region, policy type, and earned exposure
           in (0, 1].
        2. Compute latent annualized claim frequency (lambda_i) from line-of-business
           base frequency and regional/age-band relativities.
        3. Draw claim_count_i ~ Poisson(lambda_i * exposure_i).
        4. For each policy with claim_count_i > 0, simulate claim_count_i individual
           claim severities from Gamma(shape=alpha, scale=mean_sev_i / alpha) and
           sum them to obtain incurred_claim_amount_i. Policies with 0 claims
           strictly receive incurred_claim_amount_i = 0.0.
        5. Derive earned_premium_i from expected pure premium and configurable
           pricing loadings (risk margin, expense loading, profit loading) with
           mean-1.0 lognormal underwriting noise.

    Args:
        num_policies: Number of policy records to generate.
        seed: Reproducible random seed for NumPy Generator.
        expense_loading: Assumed expense ratio as a fraction of gross premium.
        profit_loading: Assumed profit margin as a fraction of gross premium.
        risk_margin: Assumed contingency/risk margin applied to pure premium.

    Returns:
        A Pandas DataFrame with columns:
        policy_id, age, region, policy_type, exposure, earned_premium,
        claim_count, incurred_claim_amount.
    """
    _validate_generator_inputs(
        num_policies=num_policies,
        expense_loading=expense_loading,
        profit_loading=profit_loading,
        risk_margin=risk_margin,
    )

    rng = np.random.default_rng(seed)

    # 1. Policy identifiers
    width = max(5, len(str(num_policies)))
    policy_ids = [f"POL-{i:0{width}d}" for i in range(1, num_policies + 1)]

    # 2. Policyholder demographics & product mix
    raw_ages = rng.normal(loc=39.0, scale=12.5, size=num_policies)
    ages = np.clip(np.rint(raw_ages), AGE_MIN, AGE_MAX).astype(int)
    age_bands = _map_age_bands(ages).astype(str)

    region_probs = [REGION_PORTFOLIO_WEIGHTS[r] for r in INDIAN_REGIONS]
    regions = rng.choice(INDIAN_REGIONS, size=num_policies, p=region_probs)

    type_probs = [POLICY_TYPE_WEIGHTS[t] for t in POLICY_TYPES]
    policy_types = rng.choice(POLICY_TYPES, size=num_policies, p=type_probs)

    # 3. Earned exposure in (0, 1]: 70% full-year policies, 30% pro-rata mid-term
    is_full_year = rng.random(num_policies) < 0.70
    partial_exposures = rng.uniform(0.15, 0.99, size=num_policies)
    exposures = np.where(is_full_year, 1.0, np.round(partial_exposures, 4))

    # 4. Latent frequency and mean severity per policy
    base_freq = np.array([POLICY_LINE_PARAMS[t].base_frequency for t in policy_types])
    base_sev = np.array([POLICY_LINE_PARAMS[t].base_severity_inr for t in policy_types])
    gamma_shapes = np.array([POLICY_LINE_PARAMS[t].gamma_shape for t in policy_types])

    reg_freq_rel = np.array([REGION_FREQUENCY_RELATIVITIES[r] for r in regions])
    reg_sev_rel = np.array([REGION_SEVERITY_RELATIVITIES[r] for r in regions])

    age_freq_rel = np.array([AGE_BAND_FREQUENCY_RELATIVITIES[ab] for ab in age_bands])
    age_sev_rel = np.array([AGE_BAND_SEVERITY_RELATIVITIES[ab] for ab in age_bands])

    # Subtle domain interaction: young Motor policyholders carry higher frequency
    young_motor_mask = (policy_types == "Motor") & (ages <= 25)
    interaction_freq = np.where(young_motor_mask, 1.20, 1.0)

    latent_annual_freq = base_freq * reg_freq_rel * age_freq_rel * interaction_freq
    latent_mean_sev = base_sev * reg_sev_rel * age_sev_rel

    # 5. Claim counts via exposure-adjusted Poisson process
    expected_claims = latent_annual_freq * exposures
    claim_counts = rng.poisson(lam=expected_claims).astype(int)

    # 6. Individual claim severities via Gamma distribution, aggregated per policy
    incurred_claims = np.zeros(num_policies, dtype=float)
    claim_indices = np.flatnonzero(claim_counts > 0)

    for idx in claim_indices:
        n_claims = int(claim_counts[idx])
        shape = float(gamma_shapes[idx])
        scale = float(latent_mean_sev[idx]) / shape
        individual_amounts = rng.gamma(shape=shape, scale=scale, size=n_claims)
        incurred_claims[idx] = round(float(np.sum(individual_amounts)), 2)

    # 7. Earned premium calibrated from expected pure premium + loadings + noise
    expected_pure_premium = expected_claims * latent_mean_sev
    technical_premium = expected_pure_premium * (1.0 + risk_margin)
    gross_multiplier = 1.0 / (1.0 - expense_loading - profit_loading)

    # Mean-1.0 lognormal underwriting/market noise: E[exp(N(-sigma^2/2, sigma^2))] = 1
    sigma = PREMIUM_UNDERWRITING_NOISE_SIGMA
    noise = rng.lognormal(mean=-0.5 * (sigma**2), sigma=sigma, size=num_policies)
    earned_premiums = np.round(
        np.maximum(technical_premium * gross_multiplier * noise, 100.0), 2
    )

    return pd.DataFrame(
        {
            "policy_id": policy_ids,
            "age": ages,
            "region": regions,
            "policy_type": policy_types,
            "exposure": exposures,
            "earned_premium": earned_premiums,
            "claim_count": claim_counts,
            "incurred_claim_amount": incurred_claims,
        }
    )
