"""An analysis as the JSON files the console draws itself.

``view_<kind>.json`` holds the numbers and ``stamps_<kind>_<band>.json`` the median
stamps of one band. A stamp is base64 text, one byte per pixel with row 0 at the top (the
brighter side of the scene is up, as in the PNG figures), on the asinh scale of its row.
"""
from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish_lab.eval import knee_pixel_types as kt
from euclid_polish_lab.io import atomic
from euclid_polish_lab.web.helpers.knee_pixel_types.analysis import BandAnalysis, Grouping, KneeType, Stacks
from euclid_polish_lab.web.helpers.knee_pixel_types.drawing import FAINTEST, STRETCH_WIDTH, stretch_limits
from euclid_polish_lab.web.helpers.knee_pixel_types.figures import FEATURES, class_feature
from euclid_polish_lab.web.helpers.knee_pixel_types.samples import (
    EDGES,
    MIN_GROUP,
    N_BINS,
    STAMP,
    bin_centers_log,
    bin_label,
)

#: Brightness axis of the density of the knee map (``log10`` σ).
HEAT_EDGES = np.linspace(-3.0, 5.0, 49)
#: Brightness axis of the histogram of a knee type (``log10`` σ).
TYPE_EDGES = np.linspace(-3.0, 5.0, 33)
#: Radii of the radial profile of an occupancy map, in HR pixels.
RADII_PX = np.arange(0, STAMP // 2 + 1)


def number(value: float | None, digits: int = 4) -> float | None:
    """A rounded number, ``None`` for a missing or non-finite one."""
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), digits)


def numbers(values: Sequence[float] | np.ndarray, digits: int = 4) -> list[float | None]:
    """Rounded numbers, ``None`` for the non-finite ones."""
    return [number(value, digits) for value in np.asarray(values, np.float64).reshape(-1)]


def write_view(path: Path, view: Mapping[str, Any]) -> None:
    """Write one browser file in the compact form."""
    atomic.write_json(path, view, allow_nan=False, separators=(",", ":"))


def bin_labels(kind: str) -> list[str]:
    """Text of every brightness bin."""
    return [bin_label(index, kind) for index in range(N_BINS)]


def scale_of(images: Sequence[np.ndarray]) -> list[float]:
    """``[low, high, linear width]`` of the asinh scale that a row of stamps shares."""
    low, high = stretch_limits(images)
    return [round(low, 4), round(high, 4), STRETCH_WIDTH]


def _bytes(fraction: np.ndarray) -> str:
    return base64.b64encode(np.round(fraction * 255).astype(np.uint8)[::-1].tobytes()).decode("ascii")


def encode_stamp(image: np.ndarray, scale: Sequence[float]) -> str:
    """A stamp on the asinh ``scale`` of :func:`scale_of`."""
    low, high, width = scale
    with np.errstate(all="ignore"):
        bottom, top = np.arcsinh(low / width), np.arcsinh(high / width)
        fraction = (np.arcsinh(np.asarray(image, np.float64) / width) - bottom) / max(top - bottom, 1e-9)
    return _bytes(np.where(np.isfinite(fraction), np.clip(fraction, 0.0, 1.0), 0.0))


def _radial_profile(image: np.ndarray) -> list[float | None]:
    """Mean of a map at each whole radius; turning a stamp keeps the radius of every pixel."""
    values = np.asarray(image, np.float64)
    height, width = values.shape
    y, x = np.mgrid[:height, :width]
    radius = np.rint(np.hypot(y - height // 2, x - width // 2)).astype(int)
    rings = [values[(radius == wanted) & np.isfinite(values)] for wanted in RADII_PX]
    return [number(ring.mean()) if ring.size else None for ring in rings]


def _stacks_view(stacks: Stacks, scale: Sequence[float]) -> dict[str, Any]:
    occupancy = np.where(np.isfinite(stacks.occupancy), np.clip(stacks.occupancy, 0.0, 1.0), 0.0)
    return {"sr": encode_stamp(stacks.sr, scale), "ref": encode_stamp(stacks.scene, scale),
            "occ": _bytes(occupancy), "radial": _radial_profile(stacks.occupancy)}


def _density(x: np.ndarray, y: np.ndarray, weight: np.ndarray, x_edges: np.ndarray,
             y_edges: np.ndarray) -> list[list[float | None]]:
    heat, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges], weights=weight)
    return [numbers(row, 3) for row in heat]


def _knee_curve(analysis: BandAnalysis) -> list[dict[str, Any] | None]:
    return [{"q20": number(stat["q20"]), "median": number(stat["median"]), "q80": number(stat["q80"]),
             "mech": number(analysis.baseline[index]), "n": int(stat["n"])}
            if stat["n"] >= MIN_GROUP else None
            for index, stat in enumerate(analysis.groupings["raw"].stats)]


def _feature_columns(grouping: Grouping, kind: str) -> dict[str, dict[str, list[float | None]]]:
    """Per group, every measure as a column over the brightness bins."""
    _, classes = class_feature(kind)
    columns: dict[str, dict[str, list[float | None]]] = {}
    for name in kt.GROUPS:
        described = [row["groups"].get(name) for row in grouping.summary]
        columns[name] = {key: [number(group[key]) if group else None for group in described]
                         for key, _, _ in FEATURES}
        columns[name]["extra"] = [number(sum(group["classes"].get(label, 0.0) for label in classes))
                                  if group else None for group in described]
    return columns


def _type_view(index: int, knee_type: KneeType) -> dict[str, Any]:
    text = knee_type.description
    histogram, _ = np.histogram(np.log10(np.clip(knee_type.bright, FAINTEST, 1e5)), bins=TYPE_EDGES,
                                weights=knee_type.weight)
    total = histogram.sum()
    return {"index": index, "prevalence": number(text["prevalence"], 5), "n": int(text["n"]),
            "mean_share": numbers(text["mean_share"]), "log_q": number(text["log_q_sigma_median"]),
            "bright_median": number(text["bright_sigma_median"]),
            "dist": number(text["nearest_source_px"], 1),
            "classes": {name: number(share) for name, share in list(text["classes"].items())[:3]},
            "hist": numbers(histogram / total if total > 0 else histogram)}


def _band_view(analysis: BandAnalysis, knees: np.ndarray, kind: str) -> dict[str, Any]:
    pixels = analysis.samples
    log_knees = np.log10(knees / analysis.sigma)
    knee_edges = np.linspace(log_knees[0] - 0.1, log_knees[-1] + 0.1, 37)
    ok = np.isfinite(pixels.log_q)
    both = ok & np.isfinite(pixels.log_q_chain)
    bright = np.log10(np.clip(pixels.bright, FAINTEST, 1e5))
    gap = kt.weighted_quantile(pixels.preference[both], pixels.weight[both], (0.2, 0.5, 0.8))
    return {
        "sigma": number(analysis.sigma), "blank_fraction": number(analysis.blank_fraction, 5),
        "n": int(ok.sum()), "logk": numbers(log_knees),
        "heat": {"x_edges": numbers(HEAT_EDGES), "y_edges": numbers(knee_edges),
                 "z": _density(bright[ok], pixels.log_q[ok], pixels.weight[ok], HEAT_EDGES, knee_edges)},
        "curve": _knee_curve(analysis),
        "features": {name: _feature_columns(grouping, kind) for name, grouping in analysis.groupings.items()},
        "types": [_type_view(index, knee_type) for index, knee_type in enumerate(analysis.types)],
        "type_mix": [numbers(column) if column.any() else None for column in analysis.type_mix().T],
        "look": {name: {str(index): numbers(row) for index, row in look.items()}
                 for name, look in analysis.look_around.items()},
        "mech": {"edges": numbers(knee_edges),
                 "z": _density(pixels.log_q_chain[both], pixels.log_q[both], pixels.weight[both],
                               knee_edges, knee_edges),
                 "gap": numbers(gap)},
    }


def analysis_view(analyses: Mapping[str, BandAnalysis], knees: np.ndarray, kind: str,
                  spec: str) -> dict[str, Any]:
    """One kind of field of one analysis, without the stamps."""
    features = [{"key": key, "label": label, "log": log} for key, label, log in FEATURES]
    features.append({"key": "extra", "label": class_feature(kind)[0], "log": False})
    return {"kind": kind, "model": spec, "knees": [float(knee) for knee in knees],
            "edges_sigma": numbers(EDGES), "centres_log": bin_centers_log().tolist(),
            "bin_labels": bin_labels(kind), "radii": [float(radius) for radius in kt.LOOK_RADII],
            "type_hist_x": numbers(TYPE_EDGES), "features": features, "groups": list(kt.GROUPS),
            "bands": {band: _band_view(analysis, knees, kind) for band, analysis in analyses.items()}}


def _group_stamps(grouping: Grouping, kind: str) -> list[dict[str, Any]]:
    """The bins that have all three groups, each row on its own scale."""
    rows = []
    for index, cells in sorted(grouping.groups.items()):
        if len(cells) != len(kt.GROUPS):
            continue
        scale = scale_of([c.stacks.sr for c in cells.values()] + [c.stacks.scene for c in cells.values()])
        rows.append({"bin": index, "label": bin_label(index, kind), "norm": scale, "cells": {
            name: _stacks_view(cell.stacks, scale)
            | {"n": cell.n, "log_q": number(cell.log_q), "learned": number(cell.preference),
               "dist": number(cell.distance, 1)}
            for name, cell in cells.items()}})
    return rows


def stamps_view(analysis: BandAnalysis, kind: str) -> dict[str, Any]:
    """The median stamps of the groups and of the knee types of one band."""
    types = []
    for knee_type in analysis.types:
        scale = scale_of([knee_type.stacks.sr, knee_type.stacks.scene])
        types.append(_stacks_view(knee_type.stacks, scale) | {"norm": scale})
    return {"side": STAMP, "radial_px": RADII_PX.tolist(),
            "groups": {name: _group_stamps(grouping, kind) for name, grouping in analysis.groupings.items()},
            "types": types}


def write_analysis(folder: Path, analyses: Mapping[str, BandAnalysis], knees: np.ndarray, kind: str,
                   spec: str) -> None:
    """The browser files of one kind of field of one model."""
    write_view(folder / f"view_{kind}.json", analysis_view(analyses, knees, kind, spec))
    for band, analysis in analyses.items():
        write_view(folder / f"stamps_{kind}_{band}.json", stamps_view(analysis, kind))
