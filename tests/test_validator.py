"""Unit tests for portfolio schema, missing-value, and domain validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from acturisk.data.generator import generate_synthetic_portfolio
from acturisk.data.validator import PortfolioValidationError, validate_portfolio_data


def _sample_valid_df() -> pd.DataFrame:
    """Return a small valid DataFrame including a zero-claim and a positive-claim row."""
    return pd.DataFrame(
        [
            {
                "policy_id": "POL-00001",
                "age": 32,
                "region": "Maharashtra",
                "policy_type": "Motor",
                "exposure": 1.0,
                "earned_premium": 12000.0,
                "claim_count": 0,
                "incurred_claim_amount": 0.0,
            },
            {
                "policy_id": "POL-00002",
                "age": 45,
                "region": "Karnataka",
                "policy_type": "Health",
                "exposure": 0.5,
                "earned_premium": 9500.0,
                "claim_count": 1,
                "incurred_claim_amount": 48000.0,
            },
        ]
    )


def test_generated_portfolio_passes_validation() -> None:
    """The 10,000-policy synthetic portfolio must pass validation with zero errors."""
    df = generate_synthetic_portfolio()
    result = validate_portfolio_data(df, strict=True)

    assert result.total_rows == 10_000
    assert result.valid_rows == 10_000
    assert result.invalid_rows == 0
    assert result.invalid_df.empty
    assert result.errors == []


def test_non_dataframe_and_empty_dataframe_raise() -> None:
    """Non-DataFrame inputs and empty DataFrames must raise PortfolioValidationError."""
    with pytest.raises(PortfolioValidationError, match="DataFrame"):
        validate_portfolio_data([{"policy_id": "POL-1"}])  # type: ignore[arg-type]

    with pytest.raises(PortfolioValidationError, match="empty"):
        validate_portfolio_data(pd.DataFrame())


def test_missing_required_columns_raises() -> None:
    """Missing required columns must raise PortfolioValidationError."""
    df = _sample_valid_df().drop(columns=["exposure", "earned_premium"])
    with pytest.raises(PortfolioValidationError, match="Missing required columns"):
        validate_portfolio_data(df)


def test_missing_values_are_quarantined_or_raise_strict() -> None:
    """Missing numeric or categorical values are quarantined when strict=False."""
    df = _sample_valid_df()
    bad_row = df.iloc[[0]].copy()
    bad_row["policy_id"] = "POL-00003"
    bad_row["earned_premium"] = np.nan
    df_with_na = pd.concat([df, bad_row], ignore_index=True)

    result = validate_portfolio_data(df_with_na, strict=False)
    assert result.valid_rows == 2
    assert result.invalid_rows == 1
    assert "Missing value in 'earned_premium'" in result.invalid_df["validation_error"].iloc[0]

    with pytest.raises(PortfolioValidationError):
        validate_portfolio_data(df_with_na, strict=True)


def test_zero_exposure_and_negative_values_are_rejected() -> None:
    """Zero exposure, negative premium, and negative claims must be quarantined."""
    df = _sample_valid_df()
    bad_rows = pd.DataFrame(
        [
            {
                "policy_id": "POL-00003",
                "age": 30,
                "region": "Delhi NCR",
                "policy_type": "Motor",
                "exposure": 0.0,
                "earned_premium": 10000.0,
                "claim_count": 0,
                "incurred_claim_amount": 0.0,
            },
            {
                "policy_id": "POL-00004",
                "age": 30,
                "region": "Gujarat",
                "policy_type": "Home",
                "exposure": 1.0,
                "earned_premium": -500.0,
                "claim_count": 0,
                "incurred_claim_amount": 0.0,
            },
            {
                "policy_id": "POL-00005",
                "age": 15,
                "region": "Tamil Nadu",
                "policy_type": "Motor",
                "exposure": 1.2,
                "earned_premium": 8000.0,
                "claim_count": -1,
                "incurred_claim_amount": -100.0,
            },
        ]
    )
    combined = pd.concat([df, bad_rows], ignore_index=True)
    result = validate_portfolio_data(combined, strict=False)

    assert result.valid_rows == 2
    assert result.invalid_rows == 3


def test_zero_claim_with_positive_incurred_amount_is_rejected() -> None:
    """Inconsistent record with 0 claims and positive incurred amount is invalid."""
    df = _sample_valid_df()
    inconsistent = df.iloc[[0]].copy()
    inconsistent["policy_id"] = "POL-00003"
    inconsistent["claim_count"] = 0
    inconsistent["incurred_claim_amount"] = 15000.0

    combined = pd.concat([df, inconsistent], ignore_index=True)
    result = validate_portfolio_data(combined, strict=False)

    assert result.valid_rows == 2
    assert result.invalid_rows == 1
    assert "Inconsistent record" in result.invalid_df["validation_error"].iloc[0]


def test_duplicate_policy_id_and_non_numeric_values_rejected() -> None:
    """Duplicate policy_id and non-numeric strings in numeric columns are rejected."""
    df = _sample_valid_df()
    dup_row = df.iloc[[0]].copy()
    non_num_row = df.iloc[[0]].copy()
    non_num_row["policy_id"] = "POL-00003"
    non_num_row["exposure"] = "invalid_number"

    combined = pd.concat([df, dup_row, non_num_row], ignore_index=True)
    result = validate_portfolio_data(combined, strict=False)

    assert result.valid_rows == 2
    assert result.invalid_rows == 2


def test_all_invalid_rows_raise_even_non_strict() -> None:
    """If zero valid rows remain after cleaning, PortfolioValidationError is raised."""
    df = _sample_valid_df()
    df["exposure"] = 0.0
    with pytest.raises(PortfolioValidationError, match="No valid records remain"):
        validate_portfolio_data(df, strict=False)


def test_infinite_values_are_quarantined() -> None:
    """Infinite values in numeric columns must be flagged and quarantined."""
    df = _sample_valid_df()
    inf_row = df.iloc[[1]].copy()
    inf_row["policy_id"] = "POL-00099"
    inf_row["earned_premium"] = np.inf
    inf_row["incurred_claim_amount"] = np.inf

    combined = pd.concat([df, inf_row], ignore_index=True)
    result = validate_portfolio_data(combined, strict=False)

    assert result.valid_rows == 2
    assert result.invalid_rows == 1
    assert "Non-finite value" in result.invalid_df["validation_error"].iloc[0]
