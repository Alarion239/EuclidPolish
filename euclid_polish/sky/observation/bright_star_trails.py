"""Blank trails of bright stars: bleeding in VIS and persistence in NISP."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from euclid_polish.sky.observation.far_field import PARAMS_PATH


def _pair(v) -> tuple[float, float]:
    return float(v[0]), float(v[1])


@dataclass(frozen=True)
class TrailParams:
    """Blank trails of bright stars: bleeding in VIS and persistence in NISP.

    Pairs of numbers are the limits of a uniform draw. Lengths and widths are in arcsec.

    Parameters
    ----------
    axis_offset_deg : float
        Angle from the strongest spike axis to the trails.
    vis_mag, vis_length, vis_width, vis_sd_ln : ndarray
        Table over VIS magnitude: median length, width, and scatter of the length in its logarithm.
    vis_split : tuple of float
        Share of the trail that lies behind the star.
    nisp_mag, nisp_prob : ndarray
        Probability of a persistence trail over VIS magnitude.
    nisp_length, nisp_split : tuple of float
        Length of a persistence trail, and the share behind the star.
    nisp_width : dict of str to tuple of float
        Width by band name.
    nisp_bow_at_50 : tuple of float
        Sideways bend 50 arcsec from the star.
    nisp_axis_scatter_deg : float
        Scatter of the direction.
    """

    axis_offset_deg: float
    vis_mag: np.ndarray
    vis_length: np.ndarray
    vis_width: np.ndarray
    vis_sd_ln: np.ndarray
    vis_split: tuple[float, float]
    nisp_mag: np.ndarray
    nisp_prob: np.ndarray
    nisp_length: tuple[float, float]
    nisp_split: tuple[float, float]
    nisp_width: dict[str, tuple[float, float]]
    nisp_bow_at_50: tuple[float, float]
    nisp_axis_scatter_deg: float

    @classmethod
    def from_payload(cls, payload: dict) -> TrailParams:
        """Read the ``trails`` block of ``bright_star_params.json``."""
        t = payload["trails"]
        vis = t["vis"]["table"]
        nisp = t["nisp"]
        return cls(
            axis_offset_deg=float(t["axis_offset_deg"]),
            vis_mag=np.array([r["mag"] for r in vis], np.float64),
            vis_length=np.array([r["length_arcsec"] for r in vis], np.float64),
            vis_width=np.array([r["width_arcsec"] for r in vis], np.float64),
            vis_sd_ln=np.clip(np.array([r["length_sd_ln"] for r in vis], np.float64), 0.2, 0.6),
            vis_split=_pair(t["vis"]["split_fraction"]),
            nisp_mag=np.array([r["mag"] for r in nisp["probability_table"]], np.float64),
            nisp_prob=np.array([r["probability"] for r in nisp["probability_table"]], np.float64),
            nisp_length=_pair(nisp["length_arcsec"]),
            nisp_split=_pair(nisp["split_fraction"]),
            nisp_width={b: _pair(v) for b, v in nisp["width_arcsec"].items()},
            nisp_bow_at_50=_pair(nisp["bow_arcsec_at_50"]),
            nisp_axis_scatter_deg=float(nisp["axis_scatter_deg"]),
        )

    @property
    def vis_mag_max(self) -> float:
        """VIS magnitude from which stars have no bleed trail."""
        return float(self.vis_mag[-1] + 0.5)

    @property
    def nisp_mag_max(self) -> float:
        """VIS magnitude from which stars have no persistence trail."""
        nz = self.nisp_mag[self.nisp_prob > 0]
        return float(nz.max() + 0.25) if nz.size else -np.inf

    def vis_length_at(self, mag: float) -> float:
        """Median length of the bleed trail of a star of VIS magnitude ``mag``, in arcsec."""
        return float(np.exp(np.interp(mag, self.vis_mag, np.log(self.vis_length))))

    def nisp_probability_at(self, mag: float) -> float:
        """Probability of a persistence trail for a star of VIS magnitude ``mag``."""
        if mag > self.nisp_mag[-1] + 0.25:
            return 0.0
        return float(np.interp(mag, self.nisp_mag, self.nisp_prob))


@lru_cache(maxsize=4)
def load_trail_params(path: str = PARAMS_PATH) -> TrailParams:
    """The trail parameters of a file, by default the measured ones. Cached by path."""
    with open(path, encoding="utf-8") as fh:
        return TrailParams.from_payload(json.load(fh))


def trail_axis(angles: np.ndarray, rel: np.ndarray, offset_deg: float) -> float:
    """Direction of the trails of a scene, which is that of the detector columns.

    Parameters
    ----------
    angles, rel : ndarray
        Directions and heights of the spikes, from :func:`spike_ridges`.
    offset_deg : float
        Measured angle from the strongest spike axis to the trails. That axis is the pair of opposite spikes
        with the largest summed height.

    Returns
    -------
    float
        Angle ``atan2(row, column)`` in radians, in [0, pi).
    """
    axes = np.mod(np.asarray(angles, np.float64), np.pi)
    rel = np.asarray(rel, np.float64)
    group = np.round(((axes - axes[0]) % np.pi) / (np.pi / 3.0)).astype(int) % 3
    heights = np.bincount(group, weights=rel, minlength=3)
    members = np.flatnonzero(group == int(np.argmax(heights)))
    strongest = axes[members[np.argmax(rel[members])]]
    return float((strongest + np.radians(offset_deg)) % np.pi)


def strip_mask(shape: tuple[int, int], y: float, x: float, axis: float,
               back: float, ahead: float, width: float, *, bow_at_50: float = 0.0,
               pixel_scale_arcsec: float) -> np.ndarray:
    """Pixels of a straight or bowed strip through a star.

    Parameters
    ----------
    shape : tuple of int
        ``(H, W)`` of the grid.
    y, x : float
        Position of the star in pixels. It may lie outside.
    axis : float
        Direction in radians, ``atan2(row, column)``.
    back, ahead : float
        Length behind and in front of the star, in arcsec.
    width : float
        Width in arcsec.
    bow_at_50 : float, optional
        Sideways bend in arcsec at 50 arcsec from the star. It grows with the square of the distance.
    pixel_scale_arcsec : float
        Pixel side of the grid.

    Returns
    -------
    ndarray of bool, shape (H, W)
    """
    ps = pixel_scale_arcsec
    gy = (np.arange(shape[0], dtype=np.float64)[:, None] - y) * ps
    gx = (np.arange(shape[1], dtype=np.float64)[None, :] - x) * ps
    c, s = np.cos(axis), np.sin(axis)
    along = gx * c + gy * s
    perp = gy * c - gx * s - bow_at_50 * (along / 50.0) ** 2
    return (along >= -back) & (along <= ahead) & (np.abs(perp) <= 0.5 * width)


def draw_trail_masks(
    rng: np.random.Generator,
    params: TrailParams,
    shape: tuple[int, int],
    ys: np.ndarray,
    xs: np.ndarray,
    vis_mags: np.ndarray,
    axis: float,
    *,
    band_names: tuple[str, ...],
    pixel_scale_arcsec: float,
) -> np.ndarray:
    """Draw the blank trails of bright stars.

    In VIS every bright star has a straight bleed trail, with the star at a random place along it. In NISP a
    star has a long, bowed persistence trail with a probability that depends on its magnitude. It is the same
    strip in Y, J and H, with a width for each band. All trails of a scene bow to the same side.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random source. The stars are drawn from the brightest to the faintest.
    params : TrailParams
        Measured lengths, widths and probabilities.
    shape : tuple of int
        ``(H, W)`` of the grid.
    ys, xs : ndarray, shape (N,)
        Positions in pixels. They may lie outside.
    vis_mags : ndarray, shape (N,)
        VIS magnitudes.
    axis : float
        Direction of the trails in radians, from :func:`trail_axis`.
    band_names : tuple of str
        Bands of the result.
    pixel_scale_arcsec : float
        Pixel side of the grid.

    Returns
    -------
    ndarray of bool, shape (H, W, len(band_names))
    """
    out = np.zeros((*shape, len(band_names)), bool)
    k_vis = band_names.index("VIS")
    nisp = [(band_names.index(b), b) for b in params.nisp_width]
    ps = pixel_scale_arcsec
    half_diag = 0.5 * np.hypot(*shape) * ps
    cy, cx = (shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0
    bow_sign = 1.0 if rng.random() < 0.5 else -1.0
    order = np.argsort(vis_mags, kind="stable")
    for i in order:
        m, y, x = float(vis_mags[i]), float(ys[i]), float(xs[i])
        if m >= max(params.vis_mag_max, params.nisp_mag_max):
            break
        dist = np.hypot(y - cy, x - cx) * ps
        if m < params.vis_mag_max:
            sd = float(np.interp(m, params.vis_mag, params.vis_sd_ln))
            length = params.vis_length_at(m) * float(np.exp(sd * rng.standard_normal()))
            f = float(rng.uniform(*params.vis_split))
            width = float(np.interp(m, params.vis_mag, params.vis_width))
            if dist - half_diag <= length:
                out[..., k_vis] |= strip_mask(shape, y, x, axis, f * length, (1.0 - f) * length,
                                              width, pixel_scale_arcsec=ps)
        if rng.random() < params.nisp_probability_at(m):
            length = float(rng.uniform(*params.nisp_length))
            f = float(rng.uniform(*params.nisp_split))
            bow = bow_sign * float(rng.uniform(*params.nisp_bow_at_50))
            ax = axis + np.radians(params.nisp_axis_scatter_deg) * float(rng.standard_normal())
            widths = [float(rng.uniform(*params.nisp_width[b])) for _, b in nisp]
            if dist - half_diag <= length:
                for (k, _), w in zip(nisp, widths, strict=True):
                    out[..., k] |= strip_mask(shape, y, x, ax, f * length, (1.0 - f) * length, w,
                                              bow_at_50=bow, pixel_scale_arcsec=ps)
    return out
