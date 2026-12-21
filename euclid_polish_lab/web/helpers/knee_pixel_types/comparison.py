"""Models compared on their sampled pixels.

Runs with the same seed draw the same uniform pixels of a field, so that two models can
be compared pixel by pixel.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish_lab.eval import knee_pixel_types as kt
from euclid_polish_lab.web.helpers.knee_pixel_types.analysis import look_around_rows
from euclid_polish_lab.web.helpers.knee_pixel_types.samples import (
    BANDS,
    EDGES,
    MIN_GROUP,
    N_BINS,
    STAMP,
    FieldSet,
    Samples,
    bin_centers_log,
    bin_label,
    cut_stamps,
)
from euclid_polish_lab.web.helpers.knee_pixel_types.views import (
    bin_labels,
    encode_stamp,
    number,
    numbers,
    scale_of,
)

#: The fields of one kind by model name.
Prepared = Mapping[str, FieldSet]
#: 20 %, 50 % and 80 % quantiles per brightness bin, ``None`` for a bin with few pixels.
Quantiles = list[np.ndarray | None]


@dataclass(frozen=True)
class KneeCurves:
    """One model in one band over the brightness bins.

    Attributes
    ----------
    n : int
        Number of pixels.
    knee, preference, baseline : list
        Quantiles of the effective knee, of the preference of the network and of the
        chain-rule knee.
    """

    n: int
    knee: Quantiles
    preference: Quantiles
    baseline: Quantiles


@dataclass(frozen=True)
class PairCell:
    """Pixels that model B reads through a lower, the same or a higher knee than model A."""

    n: int
    delta: float
    sr_a: np.ndarray
    sr_b: np.ndarray
    scene: np.ndarray


@dataclass(frozen=True)
class PairRow:
    """The three cells of one brightness bin: lower, same, higher."""

    index: int
    cells: tuple[PairCell, ...]

    def images(self) -> list[np.ndarray]:
        """Every stamp of the row."""
        return [image for cell in self.cells for image in (cell.sr_a, cell.sr_b, cell.scene)]


@dataclass(frozen=True)
class Pairs:
    """The pixels that two models share in one band: rows with enough pixels, and the summary."""

    n: int
    rows: list[PairRow]
    summary: dict[str, Any]


def _bin_quantiles(values: np.ndarray, bins: np.ndarray, weights: np.ndarray) -> Quantiles:
    quantiles: Quantiles = []
    for index in range(N_BINS):
        rows = (bins == index) & np.isfinite(values)
        quantiles.append(kt.weighted_quantile(values[rows], weights[rows], (0.2, 0.5, 0.8))
                         if rows.sum() >= MIN_GROUP else None)
    return quantiles


def knee_curves(samples: Samples, band: int) -> KneeCurves:
    """The knee curves of one model in one band."""
    pixels = samples.of_band(band)
    bins = kt.brightness_bin(pixels.bright, EDGES)
    return KneeCurves(len(pixels), _bin_quantiles(pixels.log_q, bins, pixels.weight),
                      _bin_quantiles(pixels.preference, bins, pixels.weight),
                      _bin_quantiles(pixels.log_q_chain, bins, pixels.weight))


def _mean_share(fields: FieldSet, band: int, knees: np.ndarray) -> np.ndarray:
    """Mean knee share per knee of ``knees`` and brightness bin; 0 for a knee the model lacks."""
    pixels = fields.samples.of_band(band)
    bins = kt.brightness_bin(pixels.bright, EDGES)
    rows = np.searchsorted(knees, np.round(fields.knees, 12))
    share = np.full((len(knees), N_BINS), np.nan)
    for index in range(N_BINS):
        inside = bins == index
        if inside.sum() >= MIN_GROUP:
            share[:, index] = 0.0
            share[rows, index] = np.average(pixels.share[inside], axis=0, weights=pixels.weight[inside])
    return share


def share_difference(a: FieldSet, b: FieldSet, band: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean knee share of model B minus that of model A.

    Returns
    -------
    knees : ndarray
        The knees of both models together.
    difference : ndarray
        One row per knee and one column per brightness bin, NaN for a bin with few pixels.
    """
    knees = np.unique(np.round(np.concatenate([a.knees, b.knees]), 12))
    return knees, _mean_share(b, band, knees) - _mean_share(a, band, knees)


def look_around(prepared: Prepared) -> dict[str, dict[str, dict[int, list[float]]]]:
    """Per band, model and brightness bin: the rank correlation of the effective knee with the
    brightest scene pixel within each radius."""
    look: dict[str, dict[str, dict[int, list[float]]]] = {band: {} for band in BANDS}
    for band, name in enumerate(BANDS):
        for model, fields in prepared.items():
            pixels = fields.samples.of_band(band)
            maxima = kt.neighbourhood_max(cut_stamps(pixels, fields.planes).scene)
            look[name][model] = kt.look_around(pixels.log_q, kt.brightness_bin(pixels.bright, EDGES), maxima)
    return look


def look_around_summary(look: Mapping[str, Mapping[str, Mapping[int, list[float]]]],
                        kind: str) -> dict[str, Any]:
    """The correlations of :func:`look_around` as ``summary.json`` holds them."""
    return {band: {model: look_around_rows(rows, kind) for model, rows in models.items()}
            for band, models in look.items()}


def _pixel_rows(fields: FieldSet, band: int) -> dict[tuple[str, int, int], int]:
    """Field name and position of the pixels of a band that are not blank, with their first row:
    the uniform draw comes before the one by class."""
    samples = fields.samples
    rows: dict[tuple[str, int, int], int] = {}
    for row in np.flatnonzero((samples.band == band) & ~samples.blank):
        key = (fields.refs[samples.field[row]], int(samples.y[row]), int(samples.x[row]))
        rows.setdefault(key, int(row))
    return rows


def pairs(a: FieldSet, b: FieldSet, band: int) -> Pairs | None:
    """The pixels both models sampled in one band, split by how much the knee moved.

    Returns ``None`` when the models share no pixel.
    """
    rows_a, rows_b = _pixel_rows(a, band), _pixel_rows(b, band)
    shared = [key for key in rows_a if key in rows_b]
    if not shared:
        return None
    pixels_a = a.samples.select(np.array([rows_a[key] for key in shared]))
    pixels_b = b.samples.select(np.array([rows_b[key] for key in shared]))
    delta = pixels_b.log_q - pixels_a.log_q
    bins, group_of, stats = kt.residual_groups(delta, pixels_a.bright, pixels_a.weight, EDGES)
    stamps_a, stamps_b = cut_stamps(pixels_a, a.planes), cut_stamps(pixels_b, b.planes)
    rows = []
    for index in range(N_BINS):
        members = [(bins == index) & (group_of == group) for group in range(len(kt.GROUPS))]
        if min(member.sum() for member in members) < MIN_GROUP:
            continue
        rows.append(PairRow(index, tuple(
            PairCell(int(member.sum()), float(np.median(delta[member])), kt.stack(stamps_a.sr[member]),
                     kt.stack(stamps_b.sr[member]), kt.stack(stamps_a.scene[member]))
            for member in members)))
    summary = {"n": len(shared), "bins": [
        {"label": label, "n": stat["n"], "delta_q20": stat["q20"], "delta_median": stat["median"],
         "delta_q80": stat["q80"]} for label, stat in zip(bin_labels(a.kind), stats, strict=True)]}
    return Pairs(len(shared), rows, summary)


def pairs_view(found: Pairs, models: tuple[str, str], kind: str) -> dict[str, Any]:
    """``pairs_<kind>_<band>.json``: the stamps of every bin. Without rows the console says that
    too few pixels are shared."""
    rows = []
    for row in found.rows:
        scale = scale_of(row.images())
        rows.append({"bin": row.index, "label": bin_label(row.index, kind), "norm": scale, "cells": {
            name: {"n": cell.n, "delta": number(cell.delta), "sr_a": encode_stamp(cell.sr_a, scale),
                   "sr_b": encode_stamp(cell.sr_b, scale), "ref": encode_stamp(cell.scene, scale)}
            for name, cell in zip(("lower", "same", "higher"), row.cells, strict=True)}})
    return {"side": STAMP, "models": list(models), "n": found.n, "rows": rows}


def _curves_view(prepared: Prepared, band: int) -> dict[str, Any]:
    view = {}
    for name, fields in prepared.items():
        curves = knee_curves(fields.samples, band)
        if curves.n:
            view[name] = {"knee": [None if q is None else numbers(q) for q in curves.knee],
                          "preference": [None if q is None else numbers(q) for q in curves.preference],
                          "mech": [None if q is None else number(q[1]) for q in curves.baseline]}
    return view


def curves_view(prepared: Prepared, kind: str) -> dict[str, Any]:
    """``view_<kind>.json`` of an overview: the knee curves of every model."""
    return {"kind": kind, "models": list(prepared), "centres_log": bin_centers_log().tolist(),
            "bin_labels": bin_labels(kind), "radii": [float(radius) for radius in kt.LOOK_RADII],
            "curves": {name: _curves_view(prepared, band) for band, name in enumerate(BANDS)}}


def comparison_view(prepared: Prepared, kind: str, look: Mapping[str, Any]) -> dict[str, Any]:
    """``view_<kind>.json`` of a comparison: the curves, the difference of the knee shares of the
    two models and how far around a pixel each looks."""
    a, b = prepared.values()
    differences = {}
    for band, name in enumerate(BANDS):
        knees, difference = share_difference(a, b, band)
        differences[name] = {"knees": knees.tolist(), "matrix": [numbers(row) for row in difference]}
    return curves_view(prepared, kind) | {"share_diff": differences, "look": look}
