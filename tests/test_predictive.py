"""Unit tests for frequency-severity predictive modelling and leakage prevention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from acturisk.config import RANDOM_SEED
from acturisk.data.generator import generate_synthetic_portfolio
from acturisk.modelling.predictive import (
    FORBIDDEN_LEAKAGE_FEATURES,
    PREDICTOR_FEATURES,
    predict_risk_profile,
    train_frequency_severity_models,
)


def test_reproducibility_of_modelling_pipeline() -> None:
    """Identical data and seed must produce identical holdout predictions."""
    df = generate_synthetic_portfolio(num_policies=2_000, seed=RANDOM_SEED)
    res_a = train_frequency_severity_models(df, test_size=0.20, seed=RANDOM_SEED)
    res_b = train_frequency_severity_models(df, test_size=0.20, seed=RANDOM_SEED)

    assert np.array_equal(res_a.train_indices, res_b.train_indices)
    assert np.array_equal(res_a.test_indices, res_b.test_indices)
    pd.testing.assert_frame_equal(
        res_a.holdout_predictions, res_b.holdout_predictions
    )


def test_train_test_separation_and_leakage_prevention() -> None:
    """Train/test indices must be disjoint and forbid target-leaking features."""
    df = generate_synthetic_portfolio(num_policies=2_000, seed=RANDOM_SEED)
    res = train_frequency_severity_models(df, test_size=0.20, seed=RANDOM_SEED)

    train_set = set(res.train_indices.tolist())
    test_set = set(res.test_indices.tolist())
    assert train_set.isdisjoint(test_set)
    assert len(train_set) + len(test_set) == len(df)

    # Verify strictly allowed predictors in both pipelines
    assert res.predictor_features == PREDICTOR_FEATURES
    freq_cols = set(res.frequency_pipeline.named_steps["preprocessor"].feature_names_in_)
    sev_cols = set(res.severity_pipeline.named_steps["preprocessor"].feature_names_in_)

    assert freq_cols == set(PREDICTOR_FEATURES)
    assert sev_cols == set(PREDICTOR_FEATURES)
    for forbidden in FORBIDDEN_LEAKAGE_FEATURES:
        assert forbidden not in freq_cols
        assert forbidden not in sev_cols


def test_severity_trains_only_on_positive_claims_and_handles_zero_claims() -> None:
    """Severity evaluates only on claim_count > 0; frequency/PP include zero claims."""
    df = generate_synthetic_portfolio(num_policies=2_000, seed=RANDOM_SEED)
    res = train_frequency_severity_models(df, test_size=0.20, seed=RANDOM_SEED)

    # Frequency and pure premium cover all train/holdout policies
    assert res.freq_train_metrics.policy_count == len(res.train_indices)
    assert res.freq_test_metrics.policy_count == len(res.test_indices)
    assert res.pure_premium_test_comparison.policy_count == len(res.test_indices)

    # Severity covers strictly claiming policies (a strict subset)
    assert 0 < res.sev_train_metrics.claiming_policy_count < len(res.train_indices)
    assert 0 < res.sev_test_metrics.claiming_policy_count < len(res.test_indices)

    # Zero-claim holdout rows have actual_pure_premium == 0.0 and valid predictions > 0
    zero_holdout = res.holdout_predictions[res.holdout_predictions["claim_count"] == 0]
    assert len(zero_holdout) > 0
    assert (zero_holdout["actual_pure_premium"] == 0.0).all()
    assert (zero_holdout["predicted_pure_premium"] > 0.0).all()


def test_evaluation_metrics_and_predictions_are_valid() -> None:
    """All evaluation metrics must be finite/non-negative and pure premium = freq * sev."""
    df = generate_synthetic_portfolio(num_policies=10_000, seed=RANDOM_SEED)
    res = train_frequency_severity_models(df, test_size=0.20, seed=RANDOM_SEED)

    for m in (res.freq_train_metrics, res.freq_test_metrics):
        assert np.isfinite(m.weighted_mae) and m.weighted_mae >= 0.0
        assert np.isfinite(m.weighted_rmse) and m.weighted_rmse >= 0.0
        assert np.isfinite(m.mean_poisson_deviance) and m.mean_poisson_deviance >= 0.0

    for m in (res.sev_train_metrics, res.sev_test_metrics):
        assert np.isfinite(m.weighted_mae) and m.weighted_mae >= 0.0
        assert np.isfinite(m.weighted_rmse) and m.weighted_rmse >= 0.0
        assert np.isfinite(m.mean_gamma_deviance) and m.mean_gamma_deviance >= 0.0

    # Pure premium identity on holdout predictions
    holdout = res.holdout_predictions
    assert np.allclose(
        holdout["predicted_pure_premium"],
        holdout["predicted_frequency"] * holdout["predicted_severity"],
    )

    # Aggregate holdout predicted pure premium should be reasonably close to actual
    assert abs(res.pure_premium_test_comparison.relative_error_pct) < 15.0

    # Single-profile inference helper
    profile = predict_risk_profile(
        res, age=24, region="Delhi NCR", policy_type="Motor"
    )
    assert profile["predicted_frequency"] > 0.0
    assert profile["predicted_severity"] > 0.0
    assert profile["predicted_pure_premium"] == pytest.approx(
        profile["predicted_frequency"] * profile["predicted_severity"]
    )


def test_invalid_modelling_inputs_raise() -> None:
    """Empty DataFrame, invalid test_size, or missing columns raise ValueError."""
    df = generate_synthetic_portfolio(num_policies=200, seed=RANDOM_SEED)

    with pytest.raises(ValueError, match="empty"):
        train_frequency_severity_models(df.iloc[0:0])

    with pytest.raises(ValueError, match="test_size"):
        train_frequency_severity_models(df, test_size=1.2)

    with pytest.raises(ValueError, match="Missing required columns"):
        train_frequency_severity_models(df.drop(columns=["region"]))
