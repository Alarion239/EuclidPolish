"""Proper scores of predicted colors and star-formation rates against held-out galaxies. Lower is better."""

from __future__ import annotations

import operator
from functools import reduce

import numpy as np
from scipy import sparse

from euclid_polish_lab.population.color_sfr_rows import ColorSFRRows
from euclid_polish_lab.population.conditional_color_sfr_fit import (
    COLOR_SFR_ASINH_SOFTENING,
    COLOR_SFR_SPLIT_CENSOR_LOGSFR,
)


def scored_outputs(ratio: np.ndarray, log_sfr: np.ndarray) -> np.ndarray:
    """The four scored columns: softened Y, J and H flux ratios, and the censored log SFR."""
    return np.column_stack((
        np.arcsinh(ratio / COLOR_SFR_ASINH_SOFTENING),
        np.maximum(log_sfr, COLOR_SFR_SPLIT_CENSOR_LOGSFR),
    ))


def weighted_crps(values: np.ndarray, weights: np.ndarray, observed: float) -> float:
    """Continuous ranked probability score of weighted samples at an observed value."""
    weights = weights / np.sum(weights)
    order = np.argsort(values, kind="mergesort")
    values, weights = values[order], weights[order]
    before = np.cumsum(weights) - weights
    spread = 2.0 * np.sum(weights * values * (2.0 * before + weights - 1.0))
    return float(np.sum(weights * np.abs(values - observed)) - 0.5 * spread)


def sample_crps(samples: np.ndarray, observed: float) -> float:
    """Continuous ranked probability score of equally weighted samples at an observed value."""
    samples = np.sort(samples)
    count = samples.size
    spread = 2.0 * np.sum(samples * (2 * np.arange(count) - count + 1)) / (count * count)
    return float(np.mean(np.abs(samples - observed)) - 0.5 * spread)


def energy_score(samples: np.ndarray, observed: np.ndarray) -> float:
    """Score of joint samples (one row each) at an observed vector, which also judges correlations."""
    distance = np.mean(np.linalg.norm(samples - observed, axis=1))
    separation = np.linalg.norm(samples[:, None, :] - samples[None, :, :], axis=2)
    return float(distance - 0.5 * (separation.sum() / (len(samples) * (len(samples) - 1))))


def neighborhood_weights(
    train_leaves: np.ndarray, test_leaves: np.ndarray, weight: np.ndarray,
) -> sparse.csr_matrix:
    """Weight of every training row in the prediction of every test row; each test row sums to one.

    A training row weighs its galaxy weight over that of its leaf, averaged over the trees in which
    the leaf of the test row holds training rows.

    Parameters
    ----------
    train_leaves, test_leaves : ndarray
        Leaf of every row (first axis) in every tree.
    weight : ndarray
        Galaxy weight of the training rows.
    """
    total = reduce(operator.add, (
        _tree_weights(train_leaves[:, tree], test_leaves[:, tree], weight)
        for tree in range(train_leaves.shape[1])))
    sums = np.asarray(total.sum(axis=1)).ravel()
    return sparse.csr_matrix(sparse.diags(1.0 / np.maximum(sums, 1e-300)) @ total)


def _tree_weights(
    leaf_of_training_row: np.ndarray, leaf_of_test_row: np.ndarray, weight: np.ndarray,
) -> sparse.csr_matrix:
    """The weights in one tree; a test row in a leaf without training rows has none."""
    order = np.argsort(leaf_of_training_row, kind="mergesort")
    leaves, starts, counts = np.unique(
        leaf_of_training_row[order], return_index=True, return_counts=True)
    leaf_weight = np.add.reduceat(weight[order], starts)
    position = np.clip(np.searchsorted(leaves, leaf_of_test_row), 0, leaves.size - 1)
    neighbors = np.where(leaves[position] == leaf_of_test_row, counts[position], 0)
    rows = np.repeat(np.arange(leaf_of_test_row.size), neighbors)
    offsets = np.arange(rows.size) - np.repeat(np.cumsum(neighbors) - neighbors, neighbors)
    columns = order[np.repeat(starts[position], neighbors) + offsets]
    return sparse.csr_matrix(
        (weight[columns] / np.repeat(leaf_weight[position], neighbors), (rows, columns)),
        shape=(leaf_of_test_row.size, leaf_of_training_row.size))


def weighted_skill(scores: np.ndarray, reference: np.ndarray, weight: np.ndarray) -> float:
    """Improvement over the reference prediction: 1 is perfect, 0 is no better."""
    return 1.0 - float(np.average(scores, weights=weight)) / float(np.average(reference, weights=weight))


def random_folds(rows: ColorSFRRows, fold_count: int, rng: np.random.Generator) -> np.ndarray:
    """A fold number for every row, in random order and equal shares."""
    return rng.permutation(rows.weight.size) % fold_count
