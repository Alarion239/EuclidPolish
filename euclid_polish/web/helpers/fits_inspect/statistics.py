"""Statistics of planes and 1-D images."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from euclid_polish.web.helpers.fits_inspect.opening import InspectError, hdu_at, is_image, open_fits
from euclid_polish.web.helpers.fits_inspect.planes import image_shape, physical, read_plane

#: Statistics use a strided sample of planes larger than this.
MAX_STATS_PIXELS = 4096 * 4096
VECTOR_MAX_POINTS = 4000
HIST_BINS = 128
_PERCENTILES = (0.1, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9)


def finite_or_none(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def array_stats(values: np.ndarray, *, bins: int = HIST_BINS) -> dict[str, Any]:
    """Counts, moments, robust σ, percentiles and a histogram of an array."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    finite_mask = np.isfinite(flat)
    finite = flat[finite_mask]
    out: dict[str, Any] = {
        "n": int(flat.size), "n_finite": int(finite.size),
        "n_nan": int(np.isnan(flat).sum()),
        "n_posinf": int(np.isposinf(flat).sum()), "n_neginf": int(np.isneginf(flat).sum()),
        "n_zero": int((finite == 0).sum()), "n_negative": int((finite < 0).sum()),
        "min": None, "max": None, "mean": None, "std": None, "median": None,
        "mad_std": None, "sum": None, "percentiles": {}, "histogram": None,
    }
    if not finite.size:
        return out
    pct = np.percentile(finite, _PERCENTILES)
    median = float(np.median(finite))
    out.update(
        min=float(finite.min()), max=float(finite.max()), mean=float(finite.mean()),
        std=float(finite.std()), median=median,
        mad_std=float(1.4826 * np.median(np.abs(finite - median))),
        sum=float(finite.sum()),
        percentiles={f"{p:g}": float(v) for p, v in zip(_PERCENTILES, pct, strict=True)},
    )
    lo, hi = float(pct[0]), float(pct[-1])
    if not hi > lo:
        lo, hi = float(finite.min()), float(finite.max())
    if not hi > lo:
        hi = lo + 1.0
    counts, edges = np.histogram(finite, bins=bins, range=(lo, hi))
    out["histogram"] = {
        "edges": [float(e) for e in edges], "counts": [int(c) for c in counts],
        "below": int((finite < lo).sum()), "above": int((finite > hi).sum()),
    }
    return out


def plane_stats(path: str, hdu_index: int, plane: int = 0) -> dict[str, Any]:
    """Statistics of one plane at full resolution (a strided sample above
    :data:`MAX_STATS_PIXELS`: ``sampled`` names the stride)."""
    side = int(math.isqrt(MAX_STATS_PIXELS))
    served = read_plane(path, hdu_index, plane, max_side=side, sample=True)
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
    y = [finite_or_none(v) for v in values.tolist()]
    stats = array_stats(values)
    stats.update(hdu=hdu_index, n_points=n, step=step, series={"x": x, "y": y})
    return stats
