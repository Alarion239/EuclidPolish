"""The sources around which the outskirt test measures, and the rings of r / r_Kron around them."""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from euclid_polish.config import Config
from euclid_polish_lab.eval.battery.common import MER_CATALOGUE, catalogue_column
from euclid_polish_lab.eval.battery.outskirt_network import TRIM

#: Edges of the rings in r / r_Kron.
R_EDGES = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 9.1])
#: Edges of the bins in host magnitude.
MAG_EDGES = np.array([0, 18, 19.5, 21, 22.5, 24, 99])


def ring_names() -> list[str]:
    return [f"{R_EDGES[i]:g}-{R_EDGES[i + 1]:g}" for i in range(len(R_EDGES) - 1)]


def bins(rn: np.ndarray, mag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(host magnitude bin, ring)`` indices."""
    return (np.clip(np.digitize(mag, MAG_EDGES) - 1, 0, len(MAG_EDGES) - 2),
            np.clip(np.digitize(rn, R_EDGES) - 1, 0, len(R_EDGES) - 2))


class SourceMaps(NamedTuple):
    """Per pixel of the valid grid: r / r_Kron to its best source, the distance to that source (LR px),
    its star flag and its magnitude."""

    r_norm: np.ndarray
    dist: np.ndarray
    star: np.ndarray
    mag: np.ndarray


@dataclass(frozen=True)
class Sources:
    """Elliptical sources on the valid grid of one tile or field, LR px."""

    x: np.ndarray
    y: np.ndarray
    kron: np.ndarray            # Kron radius along the major axis
    ellipticity: np.ndarray
    theta: np.ndarray           # radians, from the x axis
    star: np.ndarray
    mag: np.ndarray

    def maps(self, order: np.ndarray, shape: tuple[int, int]) -> SourceMaps:
        """The best source of every pixel: the smallest r / r_Kron within 4 r_Kron, the first in ``order``
        of two equal ones. A pixel that no source reaches has r / r_Kron = inf."""
        h, w = shape
        out = SourceMaps(np.full(shape, np.inf), np.full(shape, np.inf), np.zeros(shape, bool),
                         np.full(shape, np.nan))
        yy, xx = np.mgrid[0:h, 0:w]
        for i in order:
            reach = int(np.ceil(4 * self.kron[i] + 2))
            x0, x1 = max(0, int(self.x[i]) - reach), min(w, int(self.x[i]) + reach + 2)
            y0, y1 = max(0, int(self.y[i]) - reach), min(h, int(self.y[i]) + reach + 2)
            if x0 >= x1 or y0 >= y1:
                continue
            box = np.s_[y0:y1, x0:x1]
            dx, dy = xx[box] - self.x[i], yy[box] - self.y[i]
            u = dx * np.cos(self.theta[i]) + dy * np.sin(self.theta[i])
            v = -dx * np.sin(self.theta[i]) + dy * np.cos(self.theta[i])
            r_norm = np.sqrt(u ** 2 + (v / max(1 - self.ellipticity[i], 0.05)) ** 2) / self.kron[i]
            better = r_norm < out.r_norm[box]
            out.r_norm[box][better] = r_norm[better]
            out.dist[box][better] = np.hypot(dx, dy)[better]
            out.star[box][better] = self.star[i]
            out.mag[box][better] = self.mag[i]
        return out


def field_maps(s: dict[str, np.ndarray], field: int, shape: tuple[int, int] = (235, 235)) -> SourceMaps:
    """The maps of the detected sources ``s`` (``sources_syn.npz``) in one synthetic field."""
    sources = Sources(s["x"] - TRIM, s["y"] - TRIM, np.clip(s["kron_px"], 1.0, 25.0), s["ellipticity"],
                      s["theta"], s["star"], s["mag"])
    inside = np.flatnonzero(s["tile"] == field)
    return sources.maps(inside[np.argsort(s["mag"][inside])], shape)


def catalog() -> dict[str, np.ndarray]:
    """The MER sources of the NEXUS field, with their AB magnitude (NaN without a positive flux)."""
    t = Table.read(MER_CATALOGUE)
    out = {k: catalogue_column(t, k) for k in (
        "right_ascension", "declination", "point_like_prob", "kron_radius", "ellipticity",
        "position_angle", "flux_detection_total")}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["mag"] = np.where(out["flux_detection_total"] > 0,
                              -2.5 * np.log10(out["flux_detection_total"]) + Config.AB_ZP_UJY, np.nan)
    return out


def tile_maps(cat: dict[str, np.ndarray], header: str, shape: tuple[int, int]) -> SourceMaps:
    """The maps of the MER sources on one tile (r_Kron = KRON_RADIUS / 2.5)."""
    h, w = shape
    x, y = WCS(fits.Header.fromstring(header)).world_to_pixel_values(cat["right_ascension"],
                                                                     cat["declination"])
    kron = np.clip(np.where(np.isfinite(cat["kron_radius"]) & (cat["kron_radius"] > 0),
                            cat["kron_radius"] / 2.5, 1.5), 1.0, 25.0)
    angle = np.where(np.isfinite(cat["position_angle"]), cat["position_angle"], 0.0)
    sources = Sources(x - TRIM, y - TRIM, kron,
                      np.where(np.isfinite(cat["ellipticity"]), cat["ellipticity"], 0.0),
                      np.deg2rad(angle + 90), cat["point_like_prob"] > 0.5, cat["mag"])
    reach = 4.0 * kron + 2
    near = np.flatnonzero((sources.x > -reach) & (sources.x < w + reach)
                          & (sources.y > -reach) & (sources.y < h + reach))
    return sources.maps(near[np.argsort(np.nan_to_num(cat["mag"][near], nan=99))], shape)
