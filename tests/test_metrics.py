"""Unit tests for historical observed actuarial metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from acturisk.actuarial.metrics import (
    calculate_average_premium,
    calculate_claim_frequency,
    calculate_claim_severity,
    calculate_loss_ratio,
    calculate_pure_premium,
    summarize_portfolio,
)
from acturisk.data.generator import generate_synthetic_portfolio


def test_metrics_known_values() -> None:
    """Verify exact calculations on a small hand-computed portfolio."""
    exposure = [1.0, 0.5, 1.0, 0.5]  # sum = 3.0
    claims = [0, 1, 2, 0]  # sum = 3
    incurred = [0.0, 30_000.0, 60_000.0, 0.0]  # sum = 90,000
    premium = [10_000.0, 10_000.0, 20_000.0, 5_000.0]  # sum = 45,000

    assert calculate_claim_frequency(claims, exposure) == pytest.approx(1.0)
    assert calculate_claim_severity(incurred, claims) == pytest.approx(30_000.0)
    assert calculate_pure_premium(incurred, exposure) == pytest.approx(30_000.0)
    assert calculate_loss_ratio(incurred, premium) == pytest.approx(2.0)
    assert calculate_average_premium(premium, exposure) == pytest.approx(15_000.0)


def test_mathematical_identities_on_synthetic_portfolio() -> None:
    """Verify actuarial identities hold on the 10,000-policy synthetic portfolio."""
    df = generate_synthetic_portfolio()
    summary = summarize_portfolio(df)

    # Pure Premium == Frequency * Severity
    assert summary.pure_premium == pytest.approx(
        summary.claim_frequency * summary.claim_severity, rel=1e-9
    )
    # Pure Premium == Loss Ratio * Average Premium
    assert summary.pure_premium == pytest.approx(
        summary.loss_ratio * summary.average_premium, rel=1e-9
    )


def test_zero_denominator_safety() -> None:
    """Zero denominators must safely return 0.0 instead of raising ZeroDivisionError."""
    assert calculate_claim_frequency([0, 0], [0.0, 0.0]) == 0.0
    assert calculate_claim_severity([0.0, 0.0], [0, 0]) == 0.0
    assert calculate_pure_premium([0.0, 0.0], [0.0, 0.0]) == 0.0
    assert calculate_loss_ratio([0.0, 0.0], [0.0, 0.0]) == 0.0
    assert calculate_average_premium([0.0, 0.0], [0.0, 0.0]) == 0.0


@pytest.mark.parametrize(
    "fn,a,b",
    [
        (calculate_claim_frequency, [], []),
        (calculate_claim_frequency, [1, 2], [1.0]),
        (calculate_claim_frequency, [-1, 1], [1.0, 1.0]),
        (calculate_claim_severity, [1000.0, np.nan], [1, 1]),
        (calculate_pure_premium, [1000.0], [np.inf]),
        (calculate_loss_ratio, [1000.0], [-500.0]),
        (calculate_average_premium, [[1000.0]], [[1.0]]),
    ],
)
def test_invalid_inputs_raise_value_error(fn, a, b) -> None:
    """Empty, mismatched, negative, NaN/inf, or 2D inputs must raise ValueError."""
    with pytest.raises(ValueError):
        fn(a, b)


def test_summarize_portfolio_validation() -> None:
    """summarize_portfolio rejects empty DataFrames and missing columns."""
    with pytest.raises(ValueError, match="empty"):
        summarize_portfolio(
            pd.DataFrame(
                columns=[
                    "exposure",
                    "earned_premium",
                    "claim_count",
                    "incurred_claim_amount",
                ]
            )
        )

    with pytest.raises(ValueError, match="Missing required columns"):
        summarize_portfolio(pd.DataFrame({"exposure": [1.0]}))
