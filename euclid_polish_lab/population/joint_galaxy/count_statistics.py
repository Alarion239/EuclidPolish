"""Likelihoods and residuals of binned counts, and the errors of a least-squares fit."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln


def finite_covariance_errors(result: Any, dof: int) -> tuple[float, ...]:
    """Approximate 1-sigma errors from a least-squares Jacobian."""
    try:
        jacobian = np.asarray(result.jac, dtype=np.float64)
        covariance = np.linalg.pinv(jacobian.T @ jacobian)
        scale = 2.0 * float(result.cost) / max(1, int(dof))
        errors = np.sqrt(np.maximum(np.diag(covariance) * scale, 0.0))
    except (ValueError, np.linalg.LinAlgError):
        errors = np.full(len(result.x), np.nan, dtype=np.float64)
    return tuple(float(value) for value in errors)


def signed_poisson_residual(
    observed: np.ndarray, predicted: np.ndarray,
) -> np.ndarray:
    """Signed square-root contribution to the Cash deviance."""
    count = np.asarray(observed, dtype=np.float64)
    mean = np.clip(np.asarray(predicted, dtype=np.float64), 1e-12, None)
    term = mean - count
    positive = count > 0.0
    term[positive] += count[positive] * np.log(
        count[positive] / mean[positive]
    )
    return np.sign(mean - count) * np.sqrt(np.maximum(2.0 * term, 0.0))


def poisson_deviance(observed: np.ndarray, predicted: np.ndarray) -> float:
    predicted = np.maximum(np.asarray(predicted, dtype=np.float64), 1e-12)
    observed = np.asarray(observed, dtype=np.float64)
    logarithmic = np.zeros_like(observed)
    positive = observed > 0.0
    logarithmic[positive] = observed[positive] * np.log(
        observed[positive] / predicted[positive]
    )
    return float(2.0 * np.sum(predicted - observed + logarithmic))


def negative_binomial_nll(
    observed: np.ndarray, predicted: np.ndarray, fractional_scatter: float,
) -> float:
    """Negative-binomial NLL with ``Var(N)=mu+(tau*mu)^2``."""
    count = np.asarray(observed, dtype=np.float64)
    mean = np.clip(np.asarray(predicted, dtype=np.float64), 1e-12, None)
    tau = max(float(fractional_scatter), 1e-8)
    shape = 1.0 / tau**2
    log_probability = (
        gammaln(count + shape) - gammaln(shape) - gammaln(count + 1.0)
        + shape * (math.log(shape) - np.log(shape + mean))
        + count * (np.log(mean) - np.log(shape + mean))
    )
    return -float(np.sum(log_probability))


def signed_negative_binomial_residual(
    observed: np.ndarray, predicted: np.ndarray, fractional_scatter: float,
) -> np.ndarray:
    """Signed square-root negative-binomial deviance contribution."""
    count = np.asarray(observed, dtype=np.float64)
    mean = np.clip(np.asarray(predicted, dtype=np.float64), 1e-12, None)
    tau = max(float(fractional_scatter), 1e-8)
    shape = 1.0 / tau**2
    with np.errstate(divide="ignore", invalid="ignore"):
        first = np.where(count > 0.0, count * np.log(count / mean), 0.0)
        second = (count + shape) * np.log(
            (count + shape) / (mean + shape)
        )
    deviance = 2.0 * np.maximum(first - second, 0.0)
    return np.sign(mean - count) * np.sqrt(deviance)


def fit_fractional_overdispersion(
    observed: np.ndarray, predicted: np.ndarray,
) -> float:
    result = minimize_scalar(
        lambda log_tau: negative_binomial_nll(
            observed, predicted, math.exp(float(log_tau)),
        ),
        bounds=(math.log(1e-4), math.log(1.0)),
        method="bounded",
        options={"xatol": 1e-8},
    )
    if not result.success:
        raise RuntimeError("failed to fit count overdispersion")
    return float(math.exp(result.x))
