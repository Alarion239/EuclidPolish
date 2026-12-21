"""Statistics of planes and 1-D images."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from euclid_polish.io.tolerant import finite
from euclid_polish_lab.web.helpers.fits_inspect.opening import InspectError, hdu_at, is_image, open_fits
from euclid_polish_lab.web.helpers.fits_inspect.planes import image_shape, physical, read_plane

#: Statistics use a strided sample of planes larger than this.
MAX_STATS_PIXELS = 4096 * 4096
VECTOR_MAX_POINTS = 4000
HIST_BINS = 128
_PERCENTILES = (0.1, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9)


def array_stats(values: np.ndarray, *, bins: int = HIST_BINS) -> dict[str, Any]:
    """Counts, moments, robust σ, percentiles and a histogram of an array.

    Everything but the counts of unusable values is over the finite values; the histogram spans the outer
    percentiles, and ``below`` and ``above`` count the values outside it.
    """
    flat = np.asarray(values, dtype=np.float64).ravel()
    known = flat[np.isfinite(flat)]
    counts = {
        "n": int(flat.size), "n_finite": int(known.size),
        "n_nan": int(np.isnan(flat).sum()),
        "n_posinf": int(np.isposinf(flat).sum()), "n_neginf": int(np.isneginf(flat).sum()),
        "n_zero": int((known == 0).sum()), "n_negative": int((known < 0).sum()),
    }
    if not known.size:
        moments = dict.fromkeys(("min", "max", "mean", "std", "median", "mad_std", "sum"))
        return counts | moments | {"percentiles": {}, "histogram": None}
    percentiles = np.percentile(known, _PERCENTILES)
    median = float(np.median(known))
    return counts | {
        "min": float(known.min()), "max": float(known.max()), "mean": float(known.mean()),
        "std": float(known.std()), "median": median,
        "mad_std": float(1.4826 * np.median(np.abs(known - median))),
        "sum": float(known.sum()),
        "percentiles": {f"{p:g}": float(v) for p, v in zip(_PERCENTILES, percentiles, strict=True)},
        "histogram": _histogram(known, float(percentiles[0]), float(percentiles[-1]), bins),
    }


def _histogram(values: np.ndarray, low: float, high: float, bins: int) -> dict[str, Any]:
    """The histogram from ``low`` to ``high``, widened when they are the same value."""
    if not high > low:
        low, high = float(values.min()), float(values.max())
    if not high > low:
        high = low + 1.0
    counts, edges = np.histogram(values, bins=bins, range=(low, high))
    return {
        "edges": [float(edge) for edge in edges], "counts": [int(count) for count in counts],
        "below": int((values < low).sum()), "above": int((values > high).sum()),
    }


def plane_stats(path: str, hdu_index: int, plane: int = 0) -> dict[str, Any]:
    """Statistics of one plane at full resolution (a strided sample above
    :data:`MAX_STATS_PIXELS`: ``sampled`` names the stride)."""
    served = read_plane(path, hdu_index, plane, max_side=math.isqrt(MAX_STATS_PIXELS), sample=True)
    stats = array_stats(served.data)
    stats.update(
        hdu=hdu_index, plane=plane, index=list(served.index), shape=list(served.full_shape),
        sampled=served.bin if served.bin > 1 else None,
    )
    if served.bin > 1:
        stats["sum"] = None       # a sample's sum is not the plane's
    return stats


def vector_series(path: str, hdu_index: int) -> dict[str, Any]:
    """A 1-D image HDU as ``{x, y}`` (≤ :data:`VECTOR_MAX_POINTS`, strided) + stats."""
    with open_fits(path) as hdul:
        hdu = hdu_at(hdul, hdu_index)
        if not is_image(hdu) or len(image_shape(hdu)) != 1:
            raise InspectError(415, f"HDU {hdu_index} is not a 1-D image")
        n = image_shape(hdu)[0]
        step = max(1, math.ceil(n / VECTOR_MAX_POINTS))
        try:
            raw = np.asarray(hdu.data[::step])
        except (OSError, ValueError, TypeError) as exc:
            raise InspectError(422, f"cannot read HDU {hdu_index}: {exc}") from exc
        values = physical(raw, hdu.header)
    x = (np.arange(values.size) * step).tolist()
    y = [finite(v) for v in values.tolist()]
    stats = array_stats(values)
    stats.update(hdu=hdu_index, n_points=n, step=step, series={"x": x, "y": y})
    return stats
