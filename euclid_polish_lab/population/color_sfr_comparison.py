"""Held-out comparison of the color and star-formation forest with the joint Gaussian mixture.

Each model draws what generation would draw for a held-out galaxy. The draws get the measurement noise
of that galaxy and are scored against its measured values.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from euclid_polish.sky.generation.priors.conditional_color_sfr import (
    COLOR_SFR_RATIO_FLOOR,
    QUENCHED_BELOW_LOGSSFR,
    SFR_CLASS_QUENCHED,
    robust_band_moments,
)
from euclid_polish.sky.generation.priors.euclid_galaxy_prior import ConditionalRadiusLaw
from euclid_polish_lab.population.color_sfr_mixture import (
    ColorSFRMixtureSampler,
    fit_mixture_model,
    mixture_rows,
)
from euclid_polish_lab.population.color_sfr_rows import ColorSFRRows, read_color_sfr_rows
from euclid_polish_lab.population.color_sfr_scores import (
    energy_score,
    neighborhood_weights,
    random_folds,
    sample_crps,
    scored_outputs,
)
from euclid_polish_lab.population.conditional_color_sfr_fit import color_sfr_forest, color_sfr_split_problem

REFERENCE = "reference"
FOREST = "forest"
SCORE_NAMES = ("Y", "J", "H", "logSFR", "joint_energy")
_DRAWS = 120
_ENERGY_DRAWS = 100
_REFERENCE_DRAWS = 400
#: Errors of the PHZ values where the catalog gives none, in dex.
_USUAL_SFR_ERROR, _USUAL_MASS_ERROR = 0.3, 0.2
_CORRELATION_MAGNITUDES = ((19, 23), (23, 24), (24, 25), (25, 27))
_QUENCHED_MAGNITUDES = ((19, 21), (21, 22), (22, 23), (23, 24), (24, 25), (25, 27))
_SIZE_MAGNITUDES = ((20, 22), (22, 23))


def mixture_name(components: int) -> str:
    """Name of the mixture with this number of components."""
    return f"mixture_K{components}"


@dataclass(frozen=True)
class MeasuredGalaxies:
    """The rows of the color model with the PHZ values that only the mixture uses."""

    rows: ColorSFRRows
    flux_snr: np.ndarray
    log_mass: np.ndarray
    sfr_error: np.ndarray
    mass_error: np.ndarray

    @classmethod
    def read(cls, catalog: Path, radius_law: ConditionalRadiusLaw) -> MeasuredGalaxies:
        """Read the rows, and repeat their selection for the further columns.

        Raises
        ------
        RuntimeError
            When both selections differ.
        """
        rows = read_color_sfr_rows(catalog, radius_law=radius_law)
        table = pd.read_csv(catalog, low_memory=False)

        def column(name: str) -> np.ndarray:
            if name not in table:
                return np.full(len(table), np.nan)
            return np.asarray(pd.to_numeric(table[name], errors="coerce"), dtype=np.float64)

        def half_width(name: str, usual: float) -> np.ndarray:
            width = (0.5 * (column(f"{name}_p84") - column(f"{name}_p16")))[selected]
            return np.where(np.isfinite(width), width, usual)

        flux, error = column("flux_vis_2fwhm_aper_uJy"), column("fluxerr_vis_2fwhm_aper_uJy")
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = flux / error
        selected = (flux > 0) & (error > 0) & (snr >= 5) & (column("vis_det") == 1)
        selected &= (column("det_quality_flag") < 4) & (column("spurious_prob") <= 0.5)
        point_like = column("point_like_prob")
        selected &= (point_like >= 0) & (point_like < 0.5)
        for flag in ("flag_vis", "spurious_flag"):
            selected &= np.isnan(column(flag)) | (column(flag) == 0)
        selected &= column("point_like_flag") != 1
        for band in "yjh":
            selected &= np.isfinite(column(f"flux_{band}_2fwhm_aper_uJy"))
            selected &= column(f"fluxerr_{band}_2fwhm_aper_uJy") > 0
        ratio_y = column("flux_y_2fwhm_aper_uJy")[selected] / flux[selected]
        if ratio_y.size != rows.weight.size or not np.allclose(ratio_y, rows.ratio[:, 0]):
            raise RuntimeError("pandas selection does not reproduce read_color_sfr_rows")
        return cls(
            rows=rows, flux_snr=snr[selected],
            log_mass=column("phz_pp_median_stellarmass")[selected],
            sfr_error=half_width("phz_pp_sfr", _USUAL_SFR_ERROR),
            mass_error=half_width("phz_pp_stellarmass", _USUAL_MASS_ERROR),
        )


@dataclass(frozen=True)
class _Draws:
    """What a model predicts for one galaxy: flux ratios, log SFR and whether it is quenched."""

    ratio: np.ndarray
    log_sfr: np.ndarray
    quenched: np.ndarray


class _ForestDraws:
    """The draws of the generation sampler, from a forest that did not see the test rows."""

    def __init__(self, rows: ColorSFRRows, train: np.ndarray, test: np.ndarray) -> None:
        features, targets = color_sfr_split_problem(rows)
        weight = rows.weight[train]
        forest = color_sfr_forest(float(weight.sum()), tree_count=50, min_leaf_weight=200, max_features=0.67)
        forest.fit(features[train], targets[train], sample_weight=weight)
        self._weights = neighborhood_weights(
            forest.apply(features[train]), forest.apply(features[test]), weight)
        self._rows, self._train = rows, train

    def draw(self, index: int, rng: np.random.Generator) -> _Draws:
        """Draw for the test row with this index: a neighbor's ratios with their noise removed, and its
        SFR or, if it has none, that of another neighbor."""
        rows, start, stop = self._rows, *self._weights.indptr[index:index + 2]
        neighbors = self._train[self._weights.indices[start:stop]]
        weight = self._weights.data[start:stop]
        center, intrinsic = np.empty(3), np.empty(3)
        for band in range(3):
            center[band], observed, noise = robust_band_moments(
                rows.ratio[neighbors, band], rows.ratio_var[neighbors, band], weight)
            intrinsic[band] = max(observed - noise, 0.0)
        picked = neighbors[rng.choice(neighbors.size, _DRAWS, p=weight / weight.sum())]
        gain = intrinsic / (intrinsic + rows.ratio_var[picked])
        mean = center + gain * (rows.ratio[picked] - center)
        scatter = np.sqrt(np.maximum((1 - gain) * intrinsic, 0)) * rng.standard_normal((_DRAWS, 3))
        donors = self._with_sfr(picked, neighbors, weight, rng)
        known = rows.sfr_valid[donors]
        return _Draws(
            ratio=np.maximum(mean + scatter, COLOR_SFR_RATIO_FLOOR),
            log_sfr=np.where(known, rows.log_sfr[donors], np.nan),
            quenched=known & (rows.sfr_class[donors] == SFR_CLASS_QUENCHED),
        )

    def _with_sfr(
        self, picked: np.ndarray, neighbors: np.ndarray, weight: np.ndarray, rng: np.random.Generator,
    ) -> np.ndarray:
        """The picked rows, with a random neighbor that has an SFR in place of each row without one."""
        valid = self._rows.sfr_valid
        missing, usable = ~valid[picked], valid[neighbors]
        if not (missing.any() and usable.any()):
            return picked
        donors = picked.copy()
        share = weight[usable] / weight[usable].sum()
        donors[missing] = neighbors[usable][rng.choice(usable.sum(), int(missing.sum()), p=share)]
        return donors


@dataclass
class _Record:
    """The scores and the first noisy draw of one model for every scored galaxy."""

    crps: list[list[float]] = field(default_factory=list)
    es: list[float] = field(default_factory=list)
    w: list[float] = field(default_factory=list)
    fold: list[int] = field(default_factory=list)
    mag: list[float] = field(default_factory=list)
    lr: list[float] = field(default_factory=list)
    res: list[bool] = field(default_factory=list)
    draw_ratio: list[list[float]] = field(default_factory=list)
    draw_sfr: list[float] = field(default_factory=list)
    draw_q: list[float] = field(default_factory=list)


class HeldOutComparison:
    """Scores of the forest and of mixtures on the same held-out galaxies.

    Parameters
    ----------
    galaxies : MeasuredGalaxies
    components : sequence of int
        Number of components of each mixture.
    """

    def __init__(self, galaxies: MeasuredGalaxies, components: Sequence[int]) -> None:
        rows = galaxies.rows
        self._galaxies, self._components = galaxies, components
        self._values, self._noise, self._observed = mixture_rows(
            rows, galaxies.flux_snr, galaxies.log_mass, galaxies.sfr_error, galaxies.mass_error)
        self._outputs = scored_outputs(rows.ratio, rows.log_sfr)
        low, high = np.nanpercentile(self._outputs, (16, 84), axis=0)
        self._spread = (high - low) / 2
        self._records = {
            name: _Record() for name in (FOREST, *map(mixture_name, components), REFERENCE)}
        self._scored_rows: list[int] = []

    def run(
        self, *, folds: int, test_per_fold: int, report: Callable[[str], None],
    ) -> dict[str, np.ndarray]:
        """Fit and score every fold, report each step, and return the columns of the records file."""
        rows = self._galaxies.rows
        rng = np.random.default_rng(20261108)
        fold_of_row = random_folds(rows, folds, rng)
        for fold in range(folds):
            started = time.time()
            train = np.flatnonzero(fold_of_row != fold)
            test = np.sort(rng.choice(np.flatnonzero(fold_of_row == fold), test_per_fold, replace=False))
            reference = self._reference_outputs(train, rng)
            forest = _ForestDraws(rows, train, test)
            mixtures = self._fit_mixtures(train)
            report(f"fold {fold}: fits done in {time.time() - started:.0f}s")
            draw_rng = np.random.default_rng(fold)
            for index, row in enumerate(test):
                draws = {
                    FOREST: forest.draw(index, draw_rng), **self._mixture_draws(mixtures, row, draw_rng)}
                for name, noisy in self._with_noise(draws, row, draw_rng):
                    record = self._records[name]
                    self._score(record, row, fold, scored_outputs(noisy.ratio, noisy.log_sfr))
                    record.draw_ratio.append(noisy.ratio[0].tolist())
                    record.draw_sfr.append(float(noisy.log_sfr[0]))
                    record.draw_q.append(float(np.mean(noisy.quenched)))
                self._score(self._records[REFERENCE], row, fold, reference)
            self._scored_rows += test.tolist()
            report(f"fold {fold}: scored in {time.time() - started:.0f}s")
        return {
            "idx": np.array(self._scored_rows),
            "fold": np.array(self._records[REFERENCE].fold),
            **{f"{name}__{key}": np.array(values)
               for name, record in self._records.items() for key, values in vars(record).items()},
        }

    def _reference_outputs(self, train: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Outputs of random training galaxies, which is a prediction that ignores the inputs."""
        rows = self._galaxies.rows
        weight = rows.weight[train]
        any_row = rng.choice(train, _REFERENCE_DRAWS, replace=False, p=weight / weight.sum())
        with_sfr = rng.choice(train[rows.sfr_valid[train]], _REFERENCE_DRAWS, replace=False)
        return scored_outputs(rows.ratio[any_row], rows.log_sfr[with_sfr])

    def _fit_mixtures(self, train: np.ndarray) -> dict[str, ColorSFRMixtureSampler]:
        rows = self._galaxies.rows
        with_sfr = train[rows.sfr_valid[train]]
        return {
            mixture_name(count): ColorSFRMixtureSampler(
                fit_mixture_model(
                    self._values[train], self._noise[train], self._observed[train], rows.weight[train],
                    rows.magnitude[train], rows.sfr_valid[train], n_components=count),
                rows.log_sfr[with_sfr], rows.weight[with_sfr])
            for count in self._components}

    def _mixture_draws(
        self, mixtures: dict[str, ColorSFRMixtureSampler], row: int, rng: np.random.Generator,
    ) -> dict[str, _Draws]:
        """Draws with SFR and mass as PHZ would measure them, to compare with the catalog values."""
        galaxies, rows = self._galaxies, self._galaxies.rows
        radius = 10 ** rows.log_radius[row] if rows.resolved[row] else None
        draws = {}
        for name, sampler in mixtures.items():
            drawn = sampler.sample(rows.magnitude[row], radius, rng, size=_DRAWS)
            log_sfr = drawn[:, 3] + galaxies.sfr_error[row] * rng.standard_normal(_DRAWS)
            log_mass = drawn[:, 4] + galaxies.mass_error[row] * rng.standard_normal(_DRAWS)
            draws[name] = _Draws(drawn[:, :3], log_sfr, (log_sfr - log_mass) < QUENCHED_BELOW_LOGSSFR)
        return draws

    def _with_noise(
        self, draws: dict[str, _Draws], row: int, rng: np.random.Generator,
    ) -> Iterator[tuple[str, _Draws]]:
        """Add the correlated flux-ratio noise of the galaxy to the draws of every model."""
        factor = np.linalg.cholesky(self._noise[row, :3, :3] + 1e-12 * np.eye(3))
        for name, drawn in draws.items():
            noise = (factor @ rng.standard_normal((3, len(drawn.ratio)))).T
            yield name, _Draws(drawn.ratio + noise, drawn.log_sfr, drawn.quenched)

    def _score(self, record: _Record, row: int, fold: int, predicted: np.ndarray) -> None:
        """Score the predicted outputs; only a galaxy with an SFR has an SFR and a joint score."""
        rows, observed = self._galaxies.rows, self._outputs[row]
        has_sfr = bool(rows.sfr_valid[row])
        record.crps.append([
            sample_crps(predicted[:, output], observed[output]) if output < 3 or has_sfr else np.nan
            for output in range(4)])
        record.es.append(energy_score(
            predicted[:_ENERGY_DRAWS] / self._spread, observed / self._spread) if has_sfr else np.nan)
        record.w.append(rows.weight[row])
        record.fold.append(fold)
        record.mag.append(rows.magnitude[row])
        record.lr.append(rows.log_radius[row])
        record.res.append(bool(rows.resolved[row]))


def has_unusable_error(rows: ColorSFRRows) -> np.ndarray:
    """Rows with a ratio error over 25 times the usual one at their magnitude, in any band.

    Noise of that size makes every prediction absurdly wide, and the deconvolution of the forest trims
    the same rows, so the scores leave them out.
    """
    half_magnitude = np.floor(rows.magnitude * 2) / 2
    unusable = np.zeros(rows.magnitude.size, dtype=bool)
    for value in np.unique(half_magnitude):
        similar = half_magnitude == value
        variance = rows.ratio_var[similar]
        unusable[similar] = np.any(variance > 25 * np.median(variance, axis=0), axis=1)
    return unusable


def summarize_comparison(
    records: dict[str, np.ndarray], rows: ColorSFRRows, models: list[str], fold_count: int,
) -> dict[str, Any]:
    """Skills, correlations and quenched fractions of every model.

    Parameters
    ----------
    records : dict
        The columns of :meth:`HeldOutComparison.run`.
    rows : ColorSFRRows
        The rows that they number.
    models : list of str
        Names of the models; the forest is the one that the others are compared with.
    fold_count : int
        Number of folds in the records.
    """
    scored = records["idx"]
    keep = ~has_unusable_error(rows)[scored]
    skills = {name: _fold_skills(records, name, np.where(keep, records["reference__w"], 0.0), fold_count)
              for name in models}
    differences = {name: skills[name] - skills[FOREST] for name in models}
    measured = _take(rows, scored)
    return {
        "models": models,
        "skill": {
            name: {"mean": values.mean(0).tolist(), "folds": values.tolist(), "names": list(SCORE_NAMES)}
            for name, values in skills.items()},
        "paired_vs_forest": {
            name: {"mean": values.mean(0).tolist(),
                   "se": (values.std(0, ddof=1) / np.sqrt(fold_count)).tolist()}
            for name, values in differences.items()},
        "correlations": _correlations(records, measured, models),
        "quenched": _quenched_fractions(records, measured, models),
        "quenched_by_size": _quenched_by_size(records, measured, models),
        "junk_error_rows_excluded": float(np.mean(~keep)),
    }


def _take(rows: ColorSFRRows, index: np.ndarray) -> ColorSFRRows:
    """The rows with these numbers, in this order."""
    return rows._replace(**{
        name: values[index] for name, values in rows._asdict().items() if isinstance(values, np.ndarray)})


def _fold_skills(
    records: dict[str, np.ndarray], model: str, weight: np.ndarray, fold_count: int,
) -> np.ndarray:
    """Skill of a model per fold and score, against the prediction that ignores the inputs."""
    fold_of_record = records["reference__fold"]
    scores, reference = (
        np.column_stack((records[f"{name}__crps"], records[f"{name}__es"])) for name in (model, REFERENCE))
    return np.array([
        [_skill(scores[inside, score], reference[inside, score], weight[inside])
         for score in range(len(SCORE_NAMES))]
        for inside in (fold_of_record == fold for fold in range(fold_count))])


def _skill(scores: np.ndarray, reference: np.ndarray, weight: np.ndarray) -> float:
    used = np.isfinite(scores) & np.isfinite(reference) & (weight > 0)
    return 1 - np.average(scores[used], weights=weight[used]) / np.average(
        reference[used], weights=weight[used])


def _correlations(
    records: dict[str, np.ndarray], measured: ColorSFRRows, models: list[str],
) -> dict[str, Any]:
    """Rank correlations of the three colors and the SFR, measured and drawn, per magnitude range."""
    positive = np.all(measured.ratio > 0, 1)
    found = {}
    for bright, faint in _CORRELATION_MAGNITUDES:
        selected = (measured.magnitude >= bright) & (measured.magnitude < faint)
        selected &= measured.sfr_valid & positive
        entry: dict[str, Any] = {
            "n": int(selected.sum()),
            "Q1": _rank_correlation(measured.ratio[selected], measured.log_sfr[selected]),
        }
        for name in models:
            ratio, log_sfr = records[f"{name}__draw_ratio"], records[f"{name}__draw_sfr"]
            usable = selected & np.all(ratio > 0, 1) & np.isfinite(log_sfr)
            entry[name] = _rank_correlation(ratio[usable], log_sfr[usable])
        found[f"{bright}-{faint}"] = entry
    return found


def _rank_correlation(ratio: np.ndarray, log_sfr: np.ndarray) -> list[list[float]]:
    ratio = np.maximum(ratio, 1e-6)
    colors = [
        2.5 * np.log10(ratio[:, 0]),
        2.5 * np.log10(ratio[:, 1] / ratio[:, 0]),
        2.5 * np.log10(ratio[:, 2] / ratio[:, 1]),
    ]
    return np.asarray(spearmanr(np.column_stack((*colors, np.maximum(log_sfr, -5))))[0]).tolist()


def _quenched_fractions(
    records: dict[str, np.ndarray], measured: ColorSFRRows, models: list[str],
) -> dict[str, Any]:
    """Weighted fraction of quenched galaxies per magnitude range."""
    quenched = measured.sfr_class == SFR_CLASS_QUENCHED
    found = {}
    for bright, faint in _QUENCHED_MAGNITUDES:
        selected = (measured.magnitude >= bright) & (measured.magnitude < faint)
        known = selected & measured.sfr_valid
        found[f"{bright}-{faint}"] = {
            "Q1": float(np.average(quenched[known], weights=measured.weight[known])),
            **{name: float(np.average(
                records[f"{name}__draw_q"][selected], weights=measured.weight[selected]))
               for name in models},
        }
    return found


def _quenched_by_size(
    records: dict[str, np.ndarray], measured: ColorSFRRows, models: list[str],
) -> dict[str, Any]:
    """Fraction of quenched galaxies in each third of the sizes, for resolved bright galaxies."""
    quenched = measured.sfr_class == SFR_CLASS_QUENCHED
    found = {}
    for bright, faint in _SIZE_MAGNITUDES:
        selected = (measured.magnitude >= bright) & (measured.magnitude < faint) & measured.resolved
        third = np.digitize(
            measured.log_radius, np.quantile(measured.log_radius[selected], [1 / 3, 2 / 3]))
        entry = {}
        for number, name in enumerate(("small", "mid", "large")):
            inside = selected & (third == number)
            entry[name] = {
                "Q1": float(np.mean(quenched[inside & measured.sfr_valid])),
                **{model: float(np.mean(records[f"{model}__draw_q"][inside])) for model in models},
            }
        found[f"{bright}-{faint}"] = entry
    return found
