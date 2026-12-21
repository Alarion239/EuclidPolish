"""Cross-validated scores of settings of the color and star-formation forest."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from euclid_polish_lab.population.color_sfr_rows import ColorSFRRows
from euclid_polish_lab.population.color_sfr_scores import (
    neighborhood_weights,
    random_folds,
    scored_outputs,
    weighted_crps,
    weighted_skill,
)
from euclid_polish_lab.population.conditional_color_sfr_fit import color_sfr_forest, color_sfr_split_problem

_REFERENCE_ROWS = 6000
_SFR = 3
_OUTPUT_COUNT = 4
_MAGNITUDE_RANGES = {"bright_lt23": (-99, 23), "mid_23_25": (23, 25), "faint_ge25": (25, 99)}


@dataclass(frozen=True)
class ForestConfig:
    """The settings of a forest that are searched.

    Attributes
    ----------
    censor
        Log SFR below which the split target is cut off.
    min_leaf
        Minimum galaxy weight of a leaf.
    max_features
        Fraction of the inputs that a split may use.
    trees
        Number of trees.
    """

    censor: float
    min_leaf: float
    max_features: float
    trees: int

    @property
    def name(self) -> str:
        """Name of the settings in the result file."""
        return (f"censor={self.censor:g}|min_leaf={self.min_leaf:g}"
                f"|max_features={self.max_features:g}|trees={self.trees}")

    def as_dict(self) -> dict[str, float]:
        """The settings as they are stored."""
        return asdict(self)


@dataclass(frozen=True)
class HeldOutGalaxies:
    """The same held-out rows for every configuration, so that configurations compare in pairs.

    Attributes
    ----------
    rows
        The catalog selection.
    outputs
        The four scored columns of every row.
    folds
        Fold of every row.
    test_rows
        The scored rows of each fold.
    reference_rows
        Rows of each output that stand for a prediction that ignores the inputs.
    """

    rows: ColorSFRRows
    outputs: np.ndarray
    folds: np.ndarray
    test_rows: tuple[np.ndarray, ...]
    reference_rows: tuple[np.ndarray, ...]

    @classmethod
    def draw(
        cls, rows: ColorSFRRows, *, fold_count: int, test_per_fold: int, seed: int,
    ) -> HeldOutGalaxies:
        """Divide the rows into folds and draw the scored and the reference rows."""
        rng = np.random.default_rng(seed)
        folds = random_folds(rows, fold_count, rng)
        test_rows = []
        for fold in range(fold_count):
            members = np.flatnonzero(folds == fold)
            test_rows.append(np.sort(
                rng.choice(members, min(test_per_fold, members.size), replace=False)))
        everything, with_sfr = np.arange(rows.weight.size), np.flatnonzero(rows.sfr_valid)
        reference_rows = tuple(
            rng.choice(with_sfr if output == _SFR else everything, _REFERENCE_ROWS, replace=False)
            for output in range(_OUTPUT_COUNT))
        return cls(rows, scored_outputs(rows.ratio, rows.log_sfr), folds, tuple(test_rows), reference_rows)

    def score(self, config: ForestConfig, fold: int) -> dict[str, Any]:
        """Grow the forest without a fold and score its predictions of that fold."""
        test = self.test_rows[fold]
        train = np.flatnonzero(self.folds != fold)
        features, targets = color_sfr_split_problem(self.rows, sfr_censor_logsfr=config.censor)
        weight = self.rows.weight[train]
        forest = color_sfr_forest(
            float(np.sum(weight)), tree_count=config.trees, min_leaf_weight=config.min_leaf,
            max_features=config.max_features,
        )
        started = time.time()
        forest.fit(features[train], targets[train], sample_weight=weight)
        fit_seconds = time.time() - started
        neighbors = neighborhood_weights(
            forest.apply(features[train]), forest.apply(features[test]), weight)
        crps = np.full((test.size, _OUTPUT_COUNT), np.nan)
        for i, row in enumerate(test):
            part = slice(neighbors.indptr[i], neighbors.indptr[i + 1])
            crps[i] = self._row_crps(row, train[neighbors.indices[part]], neighbors.data[part])
        return {
            "fit_seconds": fit_seconds,
            "leaves_per_tree": float(np.mean([tree.tree_.n_leaves for tree in forest.estimators_])),
            "median_unique_rows": float(np.median(np.diff(neighbors.indptr))),
            **self._summarize(test, crps),
        }

    def _row_crps(self, row: int, neighbors: np.ndarray, weight: np.ndarray) -> list[float]:
        """Score of each output of a row; the SFR is predicted by the neighbors that have one."""
        scores = [
            weighted_crps(self.outputs[neighbors, output], weight, self.outputs[row, output])
            for output in range(_SFR)]
        if not self.rows.sfr_valid[row]:
            return [*scores, np.nan]
        known = self.rows.sfr_valid[neighbors]
        if not np.any(known):
            return [*scores, self._reference_crps(row, _SFR)]
        return [*scores, weighted_crps(
            self.outputs[neighbors[known], _SFR], weight[known], self.outputs[row, _SFR])]

    def _reference_crps(self, row: int, output: int) -> float:
        sample = self.reference_rows[output]
        return weighted_crps(
            self.outputs[sample, output], self.rows.weight[sample], self.outputs[row, output])

    def _summarize(self, test: np.ndarray, crps: np.ndarray) -> dict[str, Any]:
        """Weighted mean score and skill of each output, and the skill per magnitude range."""
        weight, magnitude = self.rows.weight[test], self.rows.magnitude[test]
        scored = np.isfinite(crps)
        reference = np.array([
            [self._reference_crps(row, output) if scored[i, output] else np.nan
             for output in range(_OUTPUT_COUNT)]
            for i, row in enumerate(test)])

        def skills(selected: np.ndarray) -> list[float | None]:
            return [
                weighted_skill(crps[used, output], reference[used, output], weight[used])
                if used.any() else None
                for output, used in enumerate((scored & selected[:, None]).T)]

        return {
            "crps": [
                float(np.average(crps[used, output], weights=weight[used]))
                for output, used in enumerate(scored.T)],
            "skill": skills(np.ones(test.size, dtype=bool)),
            "by_magnitude": {
                name: skills((magnitude >= bright) & (magnitude < faint))
                for name, (bright, faint) in _MAGNITUDE_RANGES.items()},
        }
