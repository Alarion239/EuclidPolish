"""Contours that enclose fixed shares of a population."""

from __future__ import annotations

from typing import Any

import contourpy
import numpy as np


def mass_contour_thresholds(
    density: np.ndarray,
    cell_mass: np.ndarray,
    fractions: tuple[float, ...],
) -> list[tuple[float, float]]:
    """Density thresholds enclosing fixed fractions of joint population mass."""
    values = np.asarray(density, dtype=np.float64).ravel()
    mass = np.asarray(cell_mass, dtype=np.float64).ravel()
    keep = (
        np.isfinite(values) & np.isfinite(mass)
        & (values > 0.0) & (mass > 0.0)
    )
    values, mass = values[keep], mass[keep]
    if values.size < 2 or float(np.sum(mass)) <= 0.0:
        return []
    order = np.argsort(values)[::-1]
    cumulative = np.cumsum(mass[order]) / np.sum(mass)
    return [
        (
            fraction,
            float(values[order[min(
                int(np.searchsorted(cumulative, fraction)),
                len(order) - 1,
            )]]),
        )
        for fraction in fractions
    ]


def mass_fraction_contours(
    density: np.ndarray,
    cell_mass: np.ndarray,
    x_center: np.ndarray,
    y_center: np.ndarray,
    fractions: tuple[float, ...],
) -> list[dict[str, Any]]:
    """Trace plot-ready contours enclosing the requested mass fractions.

    ``density`` and ``cell_mass`` are indexed ``[x, y]``.
    """
    generator = contourpy.contour_generator(
        x=np.asarray(x_center, dtype=np.float64),
        y=np.asarray(y_center, dtype=np.float64),
        z=np.asarray(density, dtype=np.float64).T,
        corner_mask=True,
    )
    contours = []
    seen: set[float] = set()
    for mass_fraction, level in mass_contour_thresholds(
        density, cell_mass, fractions,
    ):
        # Sparse histograms can assign more than one enclosed-mass fraction to
        # the same density threshold.  One geometric line is sufficient; its
        # label retains every represented fraction.
        rounded = round(level, 12)
        if rounded in seen:
            continue
        seen.add(rounded)
        paths = []
        for raw_vertices in generator.lines(level):
            vertices = np.asarray(raw_vertices, dtype=np.float64)
            if vertices.ndim != 2 or vertices.shape[1] < 2:
                continue
            if vertices.shape[0] < 2:
                continue
            paths.append({
                "x": vertices[:, 0].astype(float).tolist(),
                "y": vertices[:, 1].astype(float).tolist(),
            })
        if paths:
            contours.append({
                "mass_fraction": mass_fraction,
                "level": level,
                "paths": paths,
            })
    return contours
