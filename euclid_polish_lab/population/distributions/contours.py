"""Contours that enclose fixed shares of a population."""

from __future__ import annotations

from typing import Any

import contourpy
import numpy as np


def mass_contour_thresholds(
    density: np.ndarray, cell_mass: np.ndarray, fractions: tuple[float, ...],
) -> list[tuple[float, float]]:
    """Each fraction with the density above which the cells hold that share of the mass."""
    values = np.asarray(density, dtype=np.float64).ravel()
    mass = np.asarray(cell_mass, dtype=np.float64).ravel()
    keep = np.isfinite(values) & np.isfinite(mass) & (values > 0.0) & (mass > 0.0)
    values, mass = values[keep], mass[keep]
    if values.size < 2:
        return []
    order = np.argsort(values)[::-1]
    cumulative = np.cumsum(mass[order]) / np.sum(mass)
    last = len(order) - 1
    return [
        (fraction, float(values[order[min(int(np.searchsorted(cumulative, fraction)), last)]]))
        for fraction in fractions
    ]


def mass_fraction_contours(
    density: np.ndarray,
    cell_mass: np.ndarray,
    x_center: np.ndarray,
    y_center: np.ndarray,
    fractions: tuple[float, ...],
) -> list[dict[str, Any]]:
    """Trace the contours that enclose the given shares of the mass.

    ``density`` and ``cell_mass`` are indexed ``[x, y]``. Every contour has its ``mass_fraction``, its
    ``level`` and its ``paths`` as ``x`` and ``y`` lists.
    """
    generator = contourpy.contour_generator(
        x=np.asarray(x_center, dtype=np.float64),
        y=np.asarray(y_center, dtype=np.float64),
        z=np.asarray(density, dtype=np.float64).T,
        corner_mask=True,
    )
    contours = []
    seen: set[float] = set()
    for mass_fraction, level in mass_contour_thresholds(density, cell_mass, fractions):
        # A sparse histogram can have the same threshold for several fractions: one line is enough.
        if round(level, 12) in seen:
            continue
        seen.add(round(level, 12))
        paths = [
            {"x": vertices[:, 0].tolist(), "y": vertices[:, 1].tolist()}
            for vertices in (np.asarray(line, dtype=np.float64) for line in generator.lines(level))
            if vertices.ndim == 2 and vertices.shape[0] >= 2
        ]
        if paths:
            contours.append({"mass_fraction": mass_fraction, "level": level, "paths": paths})
    return contours
