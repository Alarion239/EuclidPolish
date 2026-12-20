"""The sources around which the outskirt test measures, and the rings of r / r_Kron around them."""
from __future__ import annotations

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from euclid_polish.eval.battery.common import MER_CATALOGUE, catalogue_column
from euclid_polish.eval.battery.outskirt_network import TRIM

R_EDGES = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 9.1])
MAG_EDGES = np.array([0, 18, 19.5, 21, 22.5, 24, 99])


def ring_names() -> list[str]:
    return [f"{R_EDGES[i]:g}-{R_EDGES[i + 1]:g}" for i in range(len(R_EDGES) - 1)]


def bins(rn: np.ndarray, mag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(host magnitude bin, ring)`` indices."""
    return (np.clip(np.digitize(mag, MAG_EDGES) - 1, 0, len(MAG_EDGES) - 2),
            np.clip(np.digitize(rn, R_EDGES) - 1, 0, len(R_EDGES) - 2))


def maps(s: dict, i: int, shape=(235, 235)):
    """Per valid-grid pixel of field ``i``: r / r_Kron to its best source, the
    source's star flag and magnitude."""
    sel = np.flatnonzero(s["tile"] == i)
    h, w = shape
    best = np.full(shape, np.inf)
    star = np.zeros(shape, bool)
    mag = np.full(shape, np.nan)
    yy, xx = np.mgrid[0:h, 0:w]
    for j in sel[np.argsort(s["mag"][sel])]:
        kron = np.clip(s["kron_px"][j], 1.0, 25.0)
        reach = int(np.ceil(4 * kron + 2))
        x, y = s["x"][j] - TRIM, s["y"][j] - TRIM
        x0, x1 = max(0, int(x) - reach), min(w, int(x) + reach + 2)
        y0, y1 = max(0, int(y) - reach), min(h, int(y) + reach + 2)
        if x0 >= x1 or y0 >= y1:
            continue
        dx, dy = xx[y0:y1, x0:x1] - x, yy[y0:y1, x0:x1] - y
        th = s["theta"][j]
        u = dx * np.cos(th) + dy * np.sin(th)
        v = -dx * np.sin(th) + dy * np.cos(th)
        rn = np.sqrt(u ** 2 + (v / max(1 - s["ellipticity"][j], 0.05)) ** 2) / kron
        better = rn < best[y0:y1, x0:x1]
        best[y0:y1, x0:x1][better] = rn[better]
        star[y0:y1, x0:x1][better] = s["star"][j]
        mag[y0:y1, x0:x1][better] = s["mag"][j]
    return np.minimum(best, 9.0), star, mag


def catalogue() -> dict[str, np.ndarray]:
    t = Table.read(MER_CATALOGUE)
    out = {k: catalogue_column(t, k) for k in (
        "right_ascension", "declination", "point_like_prob", "kron_radius", "ellipticity",
        "position_angle", "fwhm", "flux_detection_total", "vis_det")}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["mag"] = np.where(out["flux_detection_total"] > 0,
                              -2.5 * np.log10(out["flux_detection_total"]) + 23.9, np.nan)
    return out


def source_maps(cat: dict, header: str, shape):
    """Per valid-grid pixel: r / r_Kron to the best MER source (r_Kron =
    KRON_RADIUS / 2.5), the distance to it, its star flag and magnitude."""
    h, w = shape
    x, y = WCS(fits.Header.fromstring(header)).world_to_pixel_values(cat["right_ascension"],
                                                                     cat["declination"])
    x, y = x - TRIM, y - TRIM
    kron = np.clip(np.where(np.isfinite(cat["kron_radius"]) & (cat["kron_radius"] > 0),
                            cat["kron_radius"] / 2.5, 1.5), 1.0, 25.0)
    reach = 4.0 * kron + 2
    near = np.flatnonzero((x > -reach) & (x < w + reach) & (y > -reach) & (y < h + reach))
    best = np.full(shape, np.inf)
    dist = np.full(shape, np.inf)
    star = np.zeros(shape, bool)
    mag = np.full(shape, np.nan)
    yy, xx = np.mgrid[0:h, 0:w]
    order = near[np.argsort(np.nan_to_num(cat["mag"][near], nan=99))]
    for i in order:
        r = int(np.ceil(reach[i]))
        x0, x1 = max(0, int(x[i]) - r), min(w, int(x[i]) + r + 2)
        y0, y1 = max(0, int(y[i]) - r), min(h, int(y[i]) + r + 2)
        if x0 >= x1 or y0 >= y1:
            continue
        dx, dy = xx[y0:y1, x0:x1] - x[i], yy[y0:y1, x0:x1] - y[i]
        e = cat["ellipticity"][i] if np.isfinite(cat["ellipticity"][i]) else 0.0
        th = np.deg2rad((cat["position_angle"][i] if np.isfinite(cat["position_angle"][i]) else 0.0) + 90)
        u = dx * np.cos(th) + dy * np.sin(th)
        v = -dx * np.sin(th) + dy * np.cos(th)
        rn = np.sqrt(u ** 2 + (v / max(1 - e, 0.05)) ** 2) / kron[i]
        better = rn < best[y0:y1, x0:x1]
        best[y0:y1, x0:x1][better] = rn[better]
        dist[y0:y1, x0:x1][better] = np.hypot(dx, dy)[better]
        star[y0:y1, x0:x1][better] = cat["point_like_prob"][i] > 0.5
        mag[y0:y1, x0:x1][better] = cat["mag"][i]
    return best, dist, star, mag
