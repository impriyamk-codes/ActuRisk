"""Schema, missing-value, and domain validation for insurance portfolio data."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from acturisk.config import (
    AGE_MAX,
    AGE_MIN,
    EXPOSURE_MAX,
    EXPOSURE_MIN,
    NUMERIC_COLUMNS,
    REQUIRED_COLUMNS,
)


class PortfolioValidationError(ValueError):
    """Raised when portfolio data fails structural or strict validation."""


@dataclass(frozen=True)
class ValidationResult:
    """Structured outcome of portfolio validation and cleaning.

    Attributes:
        clean_df: Validated DataFrame ready for actuarial calculations.
        invalid_df: Quarantined rows that failed validation, with a
            'validation_error' column explaining why each row was rejected.
        total_rows: Total input row count before validation.
        valid_rows: Number of rows retained in clean_df.
        invalid_rows: Number of rows quarantined in invalid_df.
        warnings: Human-readable warning messages for non-fatal issues.
        errors: Summary error messages describing rejected records.
    """

    clean_df: pd.DataFrame
    invalid_df: pd.DataFrame
    total_rows: int
    valid_rows: int
    invalid_rows: int
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def validate_portfolio_data(
    df: pd.DataFrame,
    strict: bool = False,
) -> ValidationResult:
    """Validate and clean an insurance portfolio DataFrame.

    Performs schema verification, missing-value detection, numeric coercion,
    domain bound checks, and claim-consistency checks.

    Args:
        df: Raw input portfolio DataFrame.
        strict: If True, raises PortfolioValidationError when any invalid row
            is detected. If False, invalid rows are quarantined in invalid_df
            and valid rows are returned in clean_df.

    Returns:
        ValidationResult containing clean_df, invalid_df, and diagnostics.

    Raises:
        PortfolioValidationError: If df is not a DataFrame, is empty, is missing
            required columns, has zero valid rows remaining, or fails under
            strict=True.
    """
    if not isinstance(df, pd.DataFrame):
        raise PortfolioValidationError(
            f"Expected a pandas DataFrame, got {type(df).__name__}."
        )

    if df.empty:
        raise PortfolioValidationError("Portfolio DataFrame is empty (0 rows).")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise PortfolioValidationError(
            f"Missing required columns: {', '.join(missing_cols)}."
        )

    work = df.copy()
    total_rows = len(work)
    row_reasons: list[list[str]] = [[] for _ in range(total_rows)]

    def _flag_rows(mask: pd.Series, message: str) -> None:
        for idx in np.flatnonzero(mask.to_numpy(dtype=bool)):
            row_reasons[idx].append(message)

    # 1. Missing or blank categorical/identifier fields
    for col in ("policy_id", "region", "policy_type"):
        missing_mask = work[col].isna() | (work[col].astype(str).str.strip() == "")
        if missing_mask.any():
            _flag_rows(missing_mask, f"Missing or blank '{col}'")

    # Duplicate policy_id check (flag duplicates after the first occurrence)
    non_null_id = ~work["policy_id"].isna() & (
        work["policy_id"].astype(str).str.strip() != ""
    )
    dup_mask = non_null_id & work["policy_id"].duplicated(keep="first")
    if dup_mask.any():
        _flag_rows(dup_mask, "Duplicate 'policy_id'")

    # 2. Numeric coercion, missing-value, and finiteness checks
    for col in NUMERIC_COLUMNS:
        raw_na = work[col].isna()
        coerced = pd.to_numeric(work[col], errors="coerce")
        non_numeric_mask = (~raw_na) & coerced.isna()
        non_finite_mask = coerced.notna() & (~np.isfinite(coerced.to_numpy(dtype=float)))
        if raw_na.any():
            _flag_rows(raw_na, f"Missing value in '{col}'")
        if non_numeric_mask.any():
            _flag_rows(non_numeric_mask, f"Non-numeric value in '{col}'")
        if non_finite_mask.any():
            _flag_rows(non_finite_mask, f"Non-finite value in '{col}'")
        work[col] = coerced

    # 3. Domain & actuarial consistency checks (only where values are finite)
    age_valid = work["age"].notna() & np.isfinite(work["age"].to_numpy(dtype=float))
    _flag_rows(
        age_valid & ((work["age"] < AGE_MIN) | (work["age"] > AGE_MAX)),
        f"'age' out of bounds [{AGE_MIN}, {AGE_MAX}]",
    )
    _flag_rows(
        age_valid & (work["age"] % 1 != 0),
        "'age' must be an integer",
    )

    exp_valid = work["exposure"].notna() & np.isfinite(work["exposure"].to_numpy(dtype=float))
    _flag_rows(
        exp_valid & ((work["exposure"] <= EXPOSURE_MIN) | (work["exposure"] > EXPOSURE_MAX)),
        f"'exposure' must be in ({EXPOSURE_MIN}, {EXPOSURE_MAX}]",
    )

    prem_valid = work["earned_premium"].notna() & np.isfinite(work["earned_premium"].to_numpy(dtype=float))
    _flag_rows(
        prem_valid & (work["earned_premium"] <= 0.0),
        "'earned_premium' must be > 0",
    )

    cnt_valid = work["claim_count"].notna() & np.isfinite(work["claim_count"].to_numpy(dtype=float))
    _flag_rows(
        cnt_valid & (work["claim_count"] < 0),
        "'claim_count' must be >= 0",
    )
    _flag_rows(
        cnt_valid & (work["claim_count"] % 1 != 0),
        "'claim_count' must be an integer",
    )

    amt_valid = work["incurred_claim_amount"].notna() & np.isfinite(work["incurred_claim_amount"].to_numpy(dtype=float))
    _flag_rows(
        amt_valid & (work["incurred_claim_amount"] < 0.0),
        "'incurred_claim_amount' must be >= 0",
    )

    # Zero-claim consistency: 0 claims must always have 0.0 incurred claim amount
    zero_claim_mismatch = (
        cnt_valid
        & amt_valid
        & (work["claim_count"] == 0)
        & (work["incurred_claim_amount"] > 0.0)
    )
    _flag_rows(
        zero_claim_mismatch,
        "Inconsistent record: 'claim_count' is 0 but 'incurred_claim_amount' > 0",
    )

    # 4. Partition clean vs invalid records
    invalid_mask = pd.Series([len(r) > 0 for r in row_reasons], index=work.index)
    invalid_df = work.loc[invalid_mask].copy()
    if not invalid_df.empty:
        invalid_df["validation_error"] = [
            "; ".join(r) for r in row_reasons if len(r) > 0
        ]

    clean_df = work.loc[~invalid_mask].copy()

    errors: list[str] = []
    warnings: list[str] = []

    if not invalid_df.empty:
        unique_reasons = sorted(
            {reason for reasons in row_reasons for reason in reasons}
        )
        summary_msg = (
            f"Quarantined {len(invalid_df)} of {total_rows} records due to: "
            + "; ".join(unique_reasons)
        )
        errors.append(summary_msg)
        warnings.append(summary_msg)

        if strict:
            raise PortfolioValidationError(summary_msg)

    if clean_df.empty:
        raise PortfolioValidationError(
            "No valid records remain after validation. "
            + (errors[0] if errors else "")
        )

    # Normalize clean dtypes
    clean_df["policy_id"] = clean_df["policy_id"].astype(str).str.strip()
    clean_df["region"] = clean_df["region"].astype(str).str.strip()
    clean_df["policy_type"] = clean_df["policy_type"].astype(str).str.strip()
    clean_df["age"] = clean_df["age"].astype(int)
    clean_df["claim_count"] = clean_df["claim_count"].astype(int)
    clean_df["exposure"] = clean_df["exposure"].astype(float)
    clean_df["earned_premium"] = clean_df["earned_premium"].astype(float)
    clean_df["incurred_claim_amount"] = clean_df["incurred_claim_amount"].astype(float)
    clean_df = clean_df.reset_index(drop=True)

    return ValidationResult(
        clean_df=clean_df,
        invalid_df=invalid_df.reset_index(drop=True),
        total_rows=total_rows,
        valid_rows=len(clean_df),
        invalid_rows=len(invalid_df),
        warnings=warnings,
        errors=errors,
    )
