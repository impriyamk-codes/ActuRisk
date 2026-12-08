"""Exploratory frequency-severity predictive modelling for ActuRisk.

Implements two independent Scikit-learn baseline models:
1. Claim Frequency Model: PoissonRegressor predicting claim_count / exposure
   with exposure as sample weights.
2. Claim Severity Model: GammaRegressor trained strictly on policies with
   claim_count > 0, predicting incurred_claim_amount / claim_count with
   claim_count as sample weights.

DISCLAIMER: These models are educational analytical baselines designed to
illustrate risk-driver relationships. They are NOT validated actuarial pricing
models or production rating tariffs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import GammaRegressor, PoissonRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_gamma_deviance,
    mean_poisson_deviance,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from acturisk.config import RANDOM_SEED

PREDICTOR_FEATURES: Final[tuple[str, ...]] = ("age", "region", "policy_type")
FORBIDDEN_LEAKAGE_FEATURES: Final[tuple[str, ...]] = (
    "policy_id",
    "claim_count",
    "incurred_claim_amount",
    "earned_premium",
)

MODELLING_DISCLAIMER: Final[str] = (
    "Educational Analytical Baseline: The Poisson frequency and Gamma severity "
    "models shown here are exploratory Scikit-learn baselines. Unlike a full "
    "actuarial GLM with an explicit log-exposure offset, these models apply L2 "
    "regularization and omit formal actuarial diagnostics (standard errors, "
    "p-values, credibility weighting, and regulatory tariff validation)."
)


@dataclass(frozen=True)
class FrequencyMetrics:
    """Evaluation metrics for the claim frequency model on a data split."""

    split_name: str
    policy_count: int
    total_exposure: float
    weighted_mae: float
    weighted_rmse: float
    mean_poisson_deviance: float
    observed_frequency: float
    predicted_frequency: float


@dataclass(frozen=True)
class SeverityMetrics:
    """Evaluation metrics for the claim severity model on positive-claim records."""

    split_name: str
    claiming_policy_count: int
    total_claim_count: int
    weighted_mae: float
    weighted_rmse: float
    mean_gamma_deviance: float
    observed_severity: float
    predicted_severity: float


@dataclass(frozen=True)
class PurePremiumComparison:
    """Aggregate actual vs. predicted pure premium comparison on a data split."""

    split_name: str
    policy_count: int
    total_exposure: float
    actual_pure_premium: float
    predicted_pure_premium: float
    relative_error_pct: float


@dataclass
class ModellingResult:
    """Container for trained frequency/severity pipelines and evaluation results."""

    frequency_pipeline: Pipeline
    severity_pipeline: Pipeline
    predictor_features: tuple[str, ...]
    train_indices: np.ndarray
    test_indices: np.ndarray
    freq_train_metrics: FrequencyMetrics
    freq_test_metrics: FrequencyMetrics
    sev_train_metrics: SeverityMetrics
    sev_test_metrics: SeverityMetrics
    pure_premium_train_comparison: PurePremiumComparison
    pure_premium_test_comparison: PurePremiumComparison
    holdout_predictions: pd.DataFrame
    disclaimer: str = MODELLING_DISCLAIMER


def _build_preprocessor() -> ColumnTransformer:
    """Build an unfitted ColumnTransformer restricted to predictor features."""
    return ColumnTransformer(
        transformers=[
            ("num_age", StandardScaler(), ["age"]),
            (
                "cat_rating",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["region", "policy_type"],
            ),
        ],
        remainder="drop",
    )


def _evaluate_frequency(
    pipeline: Pipeline,
    df_split: pd.DataFrame,
    split_name: str,
) -> tuple[FrequencyMetrics, np.ndarray]:
    """Evaluate frequency pipeline on all records (including zero-claim rows)."""
    x_split = df_split[list(PREDICTOR_FEATURES)]
    exposure = df_split["exposure"].to_numpy(dtype=float)
    claims = df_split["claim_count"].to_numpy(dtype=float)

    y_true_freq = claims / exposure
    # Clip predictions strictly > 0 for Poisson deviance numerical stability
    y_pred_freq = np.clip(pipeline.predict(x_split), 1e-9, None)

    w_mae = float(mean_absolute_error(y_true_freq, y_pred_freq, sample_weight=exposure))
    w_rmse = float(
        root_mean_squared_error(y_true_freq, y_pred_freq, sample_weight=exposure)
    )
    deviance = float(
        mean_poisson_deviance(y_true_freq, y_pred_freq, sample_weight=exposure)
    )

    total_exp = float(np.sum(exposure))
    obs_freq = float(np.sum(claims) / total_exp) if total_exp > 0.0 else 0.0
    pred_freq = (
        float(np.sum(y_pred_freq * exposure) / total_exp) if total_exp > 0.0 else 0.0
    )

    metrics = FrequencyMetrics(
        split_name=split_name,
        policy_count=len(df_split),
        total_exposure=total_exp,
        weighted_mae=w_mae,
        weighted_rmse=w_rmse,
        mean_poisson_deviance=deviance,
        observed_frequency=obs_freq,
        predicted_frequency=pred_freq,
    )
    return metrics, y_pred_freq


def _evaluate_severity(
    pipeline: Pipeline,
    df_split: pd.DataFrame,
    split_name: str,
) -> SeverityMetrics:
    """Evaluate severity pipeline strictly on records with claim_count > 0."""
    pos_df = df_split[df_split["claim_count"] > 0]
    if pos_df.empty:
        raise ValueError(
            f"Cannot evaluate severity on '{split_name}' split: 0 positive-claim records."
        )

    x_pos = pos_df[list(PREDICTOR_FEATURES)]
    claim_counts = pos_df["claim_count"].to_numpy(dtype=float)
    incurred = pos_df["incurred_claim_amount"].to_numpy(dtype=float)

    y_true_sev = incurred / claim_counts
    # Gamma deviance requires strictly positive y_true and y_pred
    y_true_sev_safe = np.clip(y_true_sev, 1e-6, None)
    y_pred_sev = np.clip(pipeline.predict(x_pos), 1e-6, None)

    w_mae = float(
        mean_absolute_error(y_true_sev, y_pred_sev, sample_weight=claim_counts)
    )
    w_rmse = float(
        root_mean_squared_error(y_true_sev, y_pred_sev, sample_weight=claim_counts)
    )
    deviance = float(
        mean_gamma_deviance(y_true_sev_safe, y_pred_sev, sample_weight=claim_counts)
    )

    tot_claims = int(np.sum(claim_counts))
    obs_sev = float(np.sum(incurred) / tot_claims) if tot_claims > 0 else 0.0
    pred_sev = (
        float(np.sum(y_pred_sev * claim_counts) / tot_claims)
        if tot_claims > 0
        else 0.0
    )

    return SeverityMetrics(
        split_name=split_name,
        claiming_policy_count=len(pos_df),
        total_claim_count=tot_claims,
        weighted_mae=w_mae,
        weighted_rmse=w_rmse,
        mean_gamma_deviance=deviance,
        observed_severity=obs_sev,
        predicted_severity=pred_sev,
    )


def _compare_pure_premium(
    df_split: pd.DataFrame,
    pred_freq: np.ndarray,
    pred_sev: np.ndarray,
    split_name: str,
) -> PurePremiumComparison:
    """Compare aggregate actual vs. predicted pure premium on all split records."""
    exposure = df_split["exposure"].to_numpy(dtype=float)
    incurred = df_split["incurred_claim_amount"].to_numpy(dtype=float)
    total_exp = float(np.sum(exposure))

    actual_pp = float(np.sum(incurred) / total_exp) if total_exp > 0.0 else 0.0
    pred_pp_per_policy = pred_freq * pred_sev
    predicted_pp = (
        float(np.sum(pred_pp_per_policy * exposure) / total_exp)
        if total_exp > 0.0
        else 0.0
    )

    rel_err_pct = (
        ((predicted_pp - actual_pp) / actual_pp) * 100.0 if actual_pp > 0.0 else 0.0
    )

    return PurePremiumComparison(
        split_name=split_name,
        policy_count=len(df_split),
        total_exposure=total_exp,
        actual_pure_premium=actual_pp,
        predicted_pure_premium=predicted_pp,
        relative_error_pct=rel_err_pct,
    )


def train_frequency_severity_models(
    df: pd.DataFrame,
    test_size: float = 0.20,
    seed: int = RANDOM_SEED,
    freq_alpha: float = 1e-4,
    sev_alpha: float = 1e-3,
) -> ModellingResult:
    """Train and evaluate independent Poisson frequency and Gamma severity baselines.

    Target Leakage Prevention:
        - Splits the dataset into train and holdout sets *before* fitting any
          preprocessing (StandardScaler / OneHotEncoder).
        - Restricts predictors strictly to ('age', 'region', 'policy_type').
        - Trains severity strictly on training rows with claim_count > 0.

    Args:
        df: Validated portfolio DataFrame.
        test_size: Proportion of records reserved for holdout evaluation in (0, 1).
        seed: Reproducible random seed for train/test splitting.
        freq_alpha: L2 regularization strength for PoissonRegressor.
        sev_alpha: L2 regularization strength for GammaRegressor.

    Returns:
        ModellingResult containing fitted pipelines, train/test metrics, and
        holdout policy-level predictions.
    """
    if df.empty:
        raise ValueError("Cannot train models on an empty DataFrame.")
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be in (0, 1), got {test_size}.")

    required = set(PREDICTOR_FEATURES).union(
        {"exposure", "claim_count", "incurred_claim_amount"}
    )
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for modelling: {sorted(missing)}")

    # Reproducible train/test split before any encoding or scaling
    stratify_target = (
        df["policy_type"]
        if df["policy_type"].nunique() > 1 and int(df["policy_type"].value_counts().min()) >= 2
        else None
    )
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_target,
    )

    # 1. Claim Frequency Model (PoissonRegressor on all training policies)
    freq_pipeline = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor()),
            ("regressor", PoissonRegressor(alpha=freq_alpha, max_iter=1_000)),
        ]
    )
    x_train_freq = train_df[list(PREDICTOR_FEATURES)]
    y_train_freq = (
        train_df["claim_count"].to_numpy(dtype=float)
        / train_df["exposure"].to_numpy(dtype=float)
    )
    w_train_freq = train_df["exposure"].to_numpy(dtype=float)
    freq_pipeline.fit(x_train_freq, y_train_freq, regressor__sample_weight=w_train_freq)

    # 2. Claim Severity Model (GammaRegressor strictly on claim_count > 0 in train)
    train_pos = train_df[train_df["claim_count"] > 0]
    if train_pos.empty:
        raise ValueError("Training split contains zero claiming policies.")

    sev_pipeline = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor()),
            ("regressor", GammaRegressor(alpha=sev_alpha, max_iter=1_000)),
        ]
    )
    x_train_sev = train_pos[list(PREDICTOR_FEATURES)]
    y_train_sev = (
        train_pos["incurred_claim_amount"].to_numpy(dtype=float)
        / train_pos["claim_count"].to_numpy(dtype=float)
    )
    w_train_sev = train_pos["claim_count"].to_numpy(dtype=float)
    sev_pipeline.fit(x_train_sev, y_train_sev, regressor__sample_weight=w_train_sev)

    # 3. Evaluate Train & Holdout splits separately
    freq_train_metrics, pred_freq_train = _evaluate_frequency(
        freq_pipeline, train_df, "Train"
    )
    freq_test_metrics, pred_freq_test = _evaluate_frequency(
        freq_pipeline, test_df, "Holdout"
    )

    sev_train_metrics = _evaluate_severity(sev_pipeline, train_df, "Train")
    sev_test_metrics = _evaluate_severity(sev_pipeline, test_df, "Holdout")

    pred_sev_train = np.clip(
        sev_pipeline.predict(train_df[list(PREDICTOR_FEATURES)]), 1e-6, None
    )
    pred_sev_test = np.clip(
        sev_pipeline.predict(test_df[list(PREDICTOR_FEATURES)]), 1e-6, None
    )

    pp_train_cmp = _compare_pure_premium(
        train_df, pred_freq_train, pred_sev_train, "Train"
    )
    pp_test_cmp = _compare_pure_premium(
        test_df, pred_freq_test, pred_sev_test, "Holdout"
    )

    # 4. Assemble holdout prediction table (zero-claim rows retain actual = 0.0)
    holdout_predictions = test_df.copy()
    holdout_predictions["predicted_frequency"] = pred_freq_test
    holdout_predictions["predicted_severity"] = pred_sev_test
    holdout_predictions["predicted_pure_premium"] = pred_freq_test * pred_sev_test
    holdout_predictions["predicted_expected_loss"] = (
        holdout_predictions["predicted_pure_premium"]
        * holdout_predictions["exposure"]
    )
    holdout_predictions["actual_pure_premium"] = (
        holdout_predictions["incurred_claim_amount"] / holdout_predictions["exposure"]
    )

    return ModellingResult(
        frequency_pipeline=freq_pipeline,
        severity_pipeline=sev_pipeline,
        predictor_features=PREDICTOR_FEATURES,
        train_indices=train_df.index.to_numpy(),
        test_indices=test_df.index.to_numpy(),
        freq_train_metrics=freq_train_metrics,
        freq_test_metrics=freq_test_metrics,
        sev_train_metrics=sev_train_metrics,
        sev_test_metrics=sev_test_metrics,
        pure_premium_train_comparison=pp_train_cmp,
        pure_premium_test_comparison=pp_test_cmp,
        holdout_predictions=holdout_predictions.reset_index(drop=True),
    )


def predict_risk_profile(
    result: ModellingResult,
    age: int,
    region: str,
    policy_type: str,
) -> dict[str, float]:
    """Predict annualized frequency, severity, and pure premium for one risk profile."""
    input_df = pd.DataFrame(
        [{"age": int(age), "region": str(region), "policy_type": str(policy_type)}]
    )
    pred_freq = float(np.clip(result.frequency_pipeline.predict(input_df)[0], 1e-9, None))
    pred_sev = float(np.clip(result.severity_pipeline.predict(input_df)[0], 1e-6, None))
    return {
        "predicted_frequency": pred_freq,
        "predicted_severity": pred_sev,
        "predicted_pure_premium": pred_freq * pred_sev,
    }
