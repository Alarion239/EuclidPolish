"""Weights that turn the measured colors of the forest's rows into the true colors of its neighborhoods.

The measured NISP/VIS flux ratios of a neighborhood are the true ones blurred by the errors of the rows. The
distribution of the true ratios is estimated by nonparametric maximum likelihood (Laird 1978): it is a set of
weights on candidate colors, with no assumed shape. The candidates are the measured colors of the
neighborhood's own rows, so every color that comes out was measured on a real galaxy. Expectation
maximization finds the weights in each leaf of each tree, starting from the catalog weights:

    p_j  <-  p_j · Σ_i w_i L_ij / Σ_k L_ik p_k

with ``L_ij`` the density of what row ``i`` measured if color ``j`` were its true one.

The leaves of different trees overlap, so a row has one weight per tree. The model keeps their mean, relative
to the catalog weight, as one factor per row. On held-out Q1 rows that single factor predicts the measured
colors as well as the separate weights of all trees.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from euclid_polish.sky.generation.priors.conditional_color_sfr import (
    independent_ratio_variance,
    log_likelihood_of_true_ratios,
)
from euclid_polish_lab.population.color_sfr_rows import ColorSFRRows

#: Iterations of expectation maximization in each leaf: where the likelihood of held-out Q1 rows peaks (three
#: random halves). It is flat there, equal within its error from 50 to 200, and 0.007 per row lower at 10.
COLOR_WEIGHT_ITERATIONS = 100


def true_color_weights(
    likelihood: np.ndarray, row_weight: np.ndarray, start: np.ndarray, iterations: int,
) -> np.ndarray:
    """Maximum-likelihood weights of candidate true colors after some steps of expectation maximization.

    Parameters
    ----------
    likelihood : ndarray, (n, m)
        Density of the measurement of each row for each candidate, up to a factor per row.
    row_weight : ndarray, (n,)
        Weight of each row; they sum to one.
    start : ndarray, (m,)
        First weights of the candidates; they are positive and sum to one.
    iterations : int
        Number of steps.

    Returns
    -------
    ndarray, (m,)
        Weights that sum to one.
    """
    weights = start
    for _ in range(iterations):
        weights = weights * (likelihood.T @ (row_weight / (likelihood @ weights)))
        weights = weights / np.sum(weights)
    return weights


def row_color_weights(
    rows: ColorSFRRows,
    leaf_of_row_by_tree: Iterable[np.ndarray],
    *,
    iterations: int = COLOR_WEIGHT_ITERATIONS,
) -> np.ndarray:
    """The factor of every row: weight of its color as a true color over its weight in the catalog.

    A row with a zero or negative flux ratio is no candidate and has the factor 0, but its measurement
    counts. A row with an absurd reported error fits every candidate alike and does not move the weights.

    Parameters
    ----------
    rows : ColorSFRRows
        The rows of the forest.
    leaf_of_row_by_tree : iterable of ndarray, (n,)
        For each tree, the leaf that holds each row.
    iterations : int
        Steps of expectation maximization.

    Returns
    -------
    ndarray, (n,)
        One factor per row.
    """
    if iterations < 1:
        raise ValueError(f"colour weights need at least one iteration, not {iterations}")
    usable = np.all(rows.ratio > 0.0, axis=1)
    if not np.any(usable):
        raise ValueError("no row has three positive flux ratios")
    variance = independent_ratio_variance(rows.ratio, rows.ratio_var, rows.vis_snr)
    total, trees = np.zeros(rows.weight.size), 0
    for leaf_of_row in leaf_of_row_by_tree:
        trees += 1
        order = np.argsort(leaf_of_row, kind="stable")
        for leaf in np.split(order, np.flatnonzero(np.diff(leaf_of_row[order])) + 1):
            candidates = leaf[usable[leaf]]
            if not candidates.size:
                continue
            log_likelihood = log_likelihood_of_true_ratios(
                rows.ratio[leaf], variance[leaf], rows.vis_snr[leaf], rows.ratio[candidates])
            likelihood = np.exp(log_likelihood - np.max(log_likelihood, axis=1, keepdims=True))
            start = rows.weight[candidates] / np.sum(rows.weight[candidates])
            row_weight = rows.weight[leaf] / np.sum(rows.weight[leaf])
            total[candidates] += true_color_weights(likelihood, row_weight, start, iterations) / start
    return total / trees
