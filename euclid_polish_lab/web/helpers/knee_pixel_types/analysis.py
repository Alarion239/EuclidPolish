"""The pixels of one band of one model, grouped by the knees they are read through.

Two groupings split the pixels of each brightness bin into lower, usual and higher: by
the effective knee itself, and by its excess over the chain-rule baseline (the share that
a network with the same gradient on every knee would get), which is the preference of the
network. The knee types are clusters of the share profiles. Every group and type has its
median stamps and the occupancy: the fraction of its stamps above 1σ at each position.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish_lab.eval import knee_attribution as ka
from euclid_polish_lab.eval import knee_pixel_types as kt
from euclid_polish_lab.web.helpers.knee_pixel_types.samples import (
    EDGES,
    MIN_GROUP,
    N_BINS,
    FieldSet,
    Samples,
    Stamps,
    bin_label,
    cut_stamps,
)


@dataclass(frozen=True)
class Stacks:
    """Median stamps of a set of pixels in σ, and the occupancy around them."""

    sr: np.ndarray
    scene: np.ndarray
    occupancy: np.ndarray


@dataclass(frozen=True)
class Group:
    """The pixels of one brightness bin read through a lower, usual or higher knee.

    Attributes
    ----------
    stacks : Stacks
        Their median stamps.
    n : int
        Number of pixels.
    log_q, preference : float
        Median effective knee (``log10`` over σ) and median excess over the baseline (dex).
    distance : float
        Median distance to the nearest pixel above 1σ, in HR pixels.
    """

    stacks: Stacks
    n: int
    log_q: float
    preference: float
    distance: float


@dataclass(frozen=True)
class Grouping:
    """One split of every brightness bin.

    Attributes
    ----------
    bins : ndarray
        Brightness bin of every pixel.
    stats : list of dict
        Quantiles of the grouped value in every bin.
    groups : dict
        The groups with enough pixels: bin, then group name.
    summary : list of dict
        The row of every bin in ``summary.json``.
    """

    bins: np.ndarray
    stats: list[dict[str, Any]]
    groups: dict[int, dict[str, Group]]
    summary: list[dict[str, Any]]


@dataclass(frozen=True)
class KneeType:
    """One cluster of share profiles: its description, its stamps and its pixels."""

    description: dict[str, Any]
    stacks: Stacks
    bright: np.ndarray
    weight: np.ndarray


@dataclass(frozen=True)
class BandAnalysis:
    """Everything that is drawn and written about one band.

    Attributes
    ----------
    samples : Samples
        The pixels that are not blank.
    sigma : float
        Median noise σ in electrons.
    blank_fraction : float
        Share of the field pixels left out as blank.
    sky_level_sigma : float or None
        Median sky level of the real tiles in σ.
    baseline : list of (float or None)
        Median chain-rule knee of every brightness bin.
    groupings : dict
        ``"raw"``: by effective knee; ``"learned"``: by preference of the network.
    look_around : dict
        For both: per brightness bin, the rank correlation with the brightest scene
        pixel within each of :data:`~euclid_polish_lab.eval.knee_pixel_types.LOOK_RADII`.
    type_of : ndarray
        Knee type of every pixel, -1 for none.
    types : list of KneeType
        The knee types, ordered by effective knee.
    """

    samples: Samples
    sigma: float
    blank_fraction: float
    sky_level_sigma: float | None
    baseline: list[float | None]
    groupings: dict[str, Grouping]
    look_around: dict[str, dict[int, list[float]]]
    type_of: np.ndarray
    types: list[KneeType]

    @property
    def bins(self) -> np.ndarray:
        """Brightness bin of every pixel."""
        return self.groupings["raw"].bins

    def type_mix(self) -> np.ndarray:
        """Share of every knee type in every brightness bin, ``(types, bins)``; 0 in an empty bin."""
        mix = np.zeros((len(self.types), N_BINS))
        weight = self.samples.weight
        for index in range(N_BINS):
            rows = (self.bins == index) & (self.type_of >= 0)
            total = weight[rows].sum()
            if total > 0:
                mix[:, index] = np.bincount(self.type_of[rows], weights=weight[rows],
                                            minlength=len(self.types)) / total
        return mix

    def summary(self, kind: str) -> dict[str, Any]:
        """The entry of the band in ``summary.json``."""
        return {"noise_sigma_e": self.sigma, "n": len(self.samples), "blank_fraction": self.blank_fraction,
                "sky_level_sigma_median": self.sky_level_sigma,
                "bins": self.groupings["raw"].summary, "bins_learned": self.groupings["learned"].summary,
                "baseline_log_q_sigma_by_bin": self.baseline,
                "types": [knee_type.description for knee_type in self.types],
                "look_around": {"radii_px": list(kt.LOOK_RADII)}
                | {name: look_around_rows(look, kind) for name, look in self.look_around.items()}}


def median(values: np.ndarray) -> float | None:
    """Median of the finite values, ``None`` without any."""
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else None


def look_around_rows(look: Mapping[int, list[float]], kind: str) -> dict[str, list[float | None]]:
    """Correlations per bin label, with ``None`` for NaN."""
    return {bin_label(index, kind): [rho if np.isfinite(rho) else None for rho in row]
            for index, row in look.items()}


class _BandPixels:
    """The pixels of a band with what is measured on their stamps."""

    def __init__(self, samples: Samples, stamps: Stamps, class_names: tuple[str, ...]) -> None:
        self.samples = samples
        self.stamps = stamps
        self.class_names = class_names
        self.knee_count = kt.knee_count(samples.share)
        self.measures = kt.stamp_features(stamps.scene)

    def stack(self, rows: np.ndarray) -> Stacks:
        return Stacks(kt.stack(self.stamps.sr[rows]), kt.stack(self.stamps.scene[rows]),
                      kt.occupancy(self.stamps.scene[rows]))

    def describe(self, rows: np.ndarray) -> dict[str, Any]:
        """Measures of a set of pixels, as ``summary.json`` holds them."""
        pixels = self.samples.select(rows)
        weight = pixels.weight
        measured = {name: values[rows] for name, values in self.measures.items()}
        center = np.maximum(np.abs(measured["centre"]), 1.0)
        return {"n": len(pixels), "weight": float(weight.sum()),
                "log_q_sigma_median": median(pixels.log_q),
                "knee_count_median": median(self.knee_count[rows]),
                "log_q_mech_sigma_median": median(pixels.log_q_chain),
                "learned_dex_median": median(pixels.preference),
                "lr_block_sigma_median": median(pixels.block_sigma),
                "bright_sigma_median": median(pixels.bright),
                "mean_share": [float(v) for v in np.average(pixels.share, axis=0, weights=weight)],
                "classes": kt.weighted_mix(pixels.label, weight, self.class_names),
                "nearest_source_px": median(measured["nearest_source"]),
                "stamp_peak_sigma": median(measured["stamp_peak"]),
                "peak_ratio": median(measured["peak_ratio"]),
                "local_max": float(np.average(measured["local_max"], weights=weight)),
                "rel_slope": median(measured["slope"] / center)}

    def grouping(self, values: np.ndarray, kind: str) -> Grouping:
        """Lower, usual and higher pixels of every brightness bin by ``values``."""
        samples = self.samples
        bins, group_of, stats = kt.residual_groups(values, samples.bright, samples.weight, EDGES)
        groups: dict[int, dict[str, Group]] = {}
        summary = []
        for index, stat in enumerate(stats):
            described: dict[str, Any] = {}
            for number, name in enumerate(kt.GROUPS):
                rows = (bins == index) & (group_of == number)
                if rows.sum() < MIN_GROUP:
                    continue
                described[name] = self.describe(rows)
                groups.setdefault(index, {})[name] = Group(
                    self.stack(rows), int(rows.sum()), float(np.nanmedian(samples.log_q[rows])),
                    float(np.nanmedian(samples.preference[rows])),
                    float(np.median(self.measures["nearest_source"][rows])))
            summary.append(stat | {"label": bin_label(index, kind), "groups": described})
        return Grouping(bins, stats, groups, summary)

    def knee_types(self, type_of: np.ndarray, bins: np.ndarray) -> list[KneeType]:
        """The clusters with their prevalence and their weight in every brightness bin."""
        samples = self.samples
        total = samples.weight[type_of >= 0].sum()
        types = []
        for number in range(int(type_of.max()) + 1 if type_of.size else 0):
            rows = type_of == number
            if not rows.any():
                continue
            description = self.describe(rows)
            description["prevalence"] = float(samples.weight[rows].sum() / total)
            description["by_brightness"] = [float(samples.weight[rows & (bins == index)].sum())
                                            for index in range(N_BINS)]
            types.append(KneeType(description, self.stack(rows), samples.bright[rows], samples.weight[rows]))
        return types


def _sky_level_sigma(fields: FieldSet, band: int) -> float | None:
    return median(np.array([planes.sky_level[band] / planes.sigma[band] for planes in fields.planes
                            if planes.sky_level is not None]))


def analyze_band(fields: FieldSet, band: int, n_types: int, rng: np.random.Generator) -> BandAnalysis:
    """Group and cluster the pixels of one band.

    Parameters
    ----------
    fields : FieldSet
        Fields and pixels of one model. The band must have pixels.
    band : int
        Index of the band.
    n_types : int
        Number of clusters.
    rng : numpy.random.Generator
        Start of the clustering.
    """
    everything = fields.samples.select(fields.samples.band == band)
    samples = everything.select(~everything.blank)
    stamps = cut_stamps(samples, fields.planes)
    pixels = _BandPixels(samples, stamps,
                         ka.TRUTH_CLASSES if fields.kind == "synthetic" else ka.REAL_CLASSES)
    values = {"raw": samples.log_q, "learned": samples.preference}
    groupings = {name: pixels.grouping(value, fields.kind) for name, value in values.items()}
    bins = groupings["raw"].bins
    maxima = kt.neighbourhood_max(stamps.scene)
    type_of = kt.knee_types(samples.share, kt.balanced_weights(bins, samples.weight), fields.knees,
                            n_types, rng)
    return BandAnalysis(
        samples=samples, sigma=float(np.median(everything.sigma)),
        blank_fraction=float(everything.weight[everything.blank].sum() / everything.weight.sum()),
        sky_level_sigma=_sky_level_sigma(fields, band) if len(samples) else None,
        baseline=[median(samples.log_q_chain[bins == index]) for index in range(N_BINS)],
        groupings=groupings,
        look_around={name: kt.look_around(value, bins, maxima) for name, value in values.items()},
        type_of=type_of, types=pixels.knee_types(type_of, bins))
