"""Pixels that no exposure measured, which read exactly 0 in a merged mosaic.

A mosaic pixel is blank where every exposure that covers it is flagged invalid. A NISP exposure has its
invalid mask on its own 0.30 arcsec detector grid:

* persistence, the afterglow of earlier grism exposures: single pixels, small clusters, and long bands
  along the dispersion direction, which are the spectra of bright stars;
* cosmic rays, each masked with its neighbors;
* other invalid pixels, such as clusters of bad pixels.

Every exposure is resampled bilinearly onto the 0.10 arcsec grid of the mosaic, so one invalid detector
pixel removes about 6x6 mosaic pixels. With one exposure a DR1 field loses 5 to 9% of its NISP pixels,
with two about 0.9%, with three about 0.13%. The rates are fitted to regions of real mosaics with a single
exposure, and ``blank_pixel_params.json`` names the source of every number. ``"dr1"`` masks persistence of
five hours of grism exposures, ``"q1"`` of one exposure, which is about a quarter of it.

**Star cores.** The core of a bright star is invalid in an exposure once its peak passes a level, because
it is saturated or taken for a cosmic ray. Half of the real cores are blank near a predicted peak of 15 ke-
(Q1) and 23 ke- (DR1) in NISP and 1.8 Me- in VIS, in a round patch about an arcsecond across. Every
exposure must lose the core, so more exposures save more of the marginal stars. Smooth galaxy light is
recorded well above those levels and loses only its brightest pixels. VIS gets star cores only, because
its other blanks are rare: 0.1% with two exposures.

**Bands.** Y, J and H of one dither are taken at one pointing. They share the bands and the other invalid
pixels, part of the persistence clusters, and no cosmic rays.

**Persistence light.** Releases with a ``persistence_light`` block, such as ``"dr1_light2"``, also keep the
persistence that the mask missed, as positive light on the detector grid. A masked cluster has a faint halo
on its eight neighbors, and fainter clusters are not masked at all. After resampling, one lit detector
pixel is a rotated square of 0.6 arcsec in NISP only, often beside a blank. The mosaic is the median of the
valid exposures. With one or two exposures a spot keeps all or half of its light; with three or more, light
in one exposure moves the median by about the noise of an exposure at most. So the light shows where few
exposures overlap.

These releases also shift the detector grid from band to band, by 0.5 to 1.5 arcsec from J to H and from H
to Y, in one direction per field, as measured on DR1. With that shift most persistence clusters are the same
in all three bands.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit
from scipy.ndimage import binary_dilation, label, maximum_filter

from euclid_polish.sky.observation.noise import _median_stack_scale, _resampled_exposures

#: Bands of a blank mask, in the order of :meth:`BlankPixelModel.blank_mask`
#: (bit ``k`` of the per-exposure invalid bits is band ``k``).
BAND_NAMES = ("VIS", "Y_E", "J_E", "H_E")
#: Bands that get persistence, cosmic-ray and bad-pixel blanks.
BLANK_BAND_NAMES = ("Y_E", "J_E", "H_E")
#: Detector pixel over mosaic pixel (0.30" / 0.10").
DETECTOR_FACTOR = 3
#: Detector edges crossing a field, per mosaic pixel of its diagonal. Of real
#: DR1 fields, 54% of 25.5" crops and 19% of 64" windows hold a single
#: exposure count: a Poisson count of mean 0.62 and 1.66 for diagonals of 360
#: and 905 pixels.
SEAM_RATE_PER_PIXEL = 1.75e-3

_BIT = {name: np.uint8(1 << k) for k, name in enumerate(BAND_NAMES)}
_ALL = np.uint8((1 << len(BAND_NAMES)) - 1)
_NISP = np.uint8(sum(int(_BIT[name]) for name in BLANK_BAND_NAMES))
# A core is traced from this share of its blanking level, so a source's
# scatter can still lift it over the level.
_CORE_CANDIDATE_SHARE = 0.25
_PLUS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
# Persistence masks resemble each other along J -> H -> Y.
_CHAIN = ("J_E", "H_E", "Y_E")
_PARAMS_PATH = Path(__file__).with_name("blank_pixel_params.json")
_STAMPS_PER_MIX = 512
_NEIGHBOURS_4 = ((0, 1), (1, 0), (0, -1), (-1, 0))
_NEIGHBOURS_8 = tuple((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0))


@lru_cache(maxsize=1)
def _all_params() -> dict:
    with open(_PARAMS_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def blank_pixel_releases() -> tuple[str, ...]:
    """Names of the releases with fitted rates.

    Returns
    -------
    tuple of str
        Values for :class:`BlankPixelModel` and for the setting ``blank_pixels``.
    """
    return tuple(key for key in _all_params() if not key.startswith("_"))


class _Stamps:
    """A fixed library of clusters of invalid pixels, drawn from a mixture of shapes.

    A shape is a connected cluster of detector pixels, grown by its four or eight neighbors, as cosmic rays
    are masked. A random entry of the library is a random draw from the mixture.
    """

    def __init__(self, shapes: list, seed: int) -> None:
        rng = np.random.default_rng(seed)
        weights = np.array([row[2] for row in shapes], dtype=np.float64)
        picks = rng.choice(len(shapes), size=_STAMPS_PER_MIX, p=weights / weights.sum())
        clusters = [self._cluster(int(shapes[i][0]), int(shapes[i][1]), rng) for i in picks]
        self.counts = np.array([len(c) for c in clusters], dtype=np.int32)
        self.offsets = np.zeros((_STAMPS_PER_MIX, int(self.counts.max()), 2), dtype=np.int32)
        for k, cells in enumerate(clusters):
            self.offsets[k, :len(cells)] = cells
        # The eight-neighbor ring around each cluster (where its halo lies).
        rings = [sorted({(y + a, x + b) for y, x in cells for a, b in _NEIGHBOURS_8} - set(cells))
                 for cells in clusters]
        self.ring_counts = np.array([len(r) for r in rings], dtype=np.int32)
        self.ring_offsets = np.zeros((_STAMPS_PER_MIX, int(self.ring_counts.max()), 2), dtype=np.int32)
        for k, cells in enumerate(rings):
            self.ring_offsets[k, :len(cells)] = cells

    @staticmethod
    def _cluster(cells: int, growth: int, rng: np.random.Generator) -> list:
        core = [(0, 0)]
        while len(core) < cells:
            y, x = core[int(rng.integers(len(core)))]
            dy, dx = _NEIGHBOURS_4[int(rng.integers(4))]
            if (y + dy, x + dx) not in core:
                core.append((y + dy, x + dx))
        grown = set(core)
        if growth:
            neighbours = _NEIGHBOURS_4 if growth == 1 else _NEIGHBOURS_8
            grown |= {(y + a, x + b) for y, x in core for a, b in neighbours}
        return sorted(grown)


@dataclass(frozen=True)
class _Clusters:
    """Library indices and detector positions of drawn clusters."""

    index: np.ndarray
    y: np.ndarray
    x: np.ndarray

    def kept(self, keep: np.ndarray) -> _Clusters:
        return _Clusters(self.index[keep], self.y[keep], self.x[keep])

    def joined(self, other: _Clusters) -> _Clusters:
        return _Clusters(np.concatenate([self.index, other.index]),
                         np.concatenate([self.y, other.y]),
                         np.concatenate([self.x, other.x]))


def _draw_clusters(side: int, density: float, rng: np.random.Generator) -> _Clusters:
    count = int(rng.poisson(density * side * side))
    return _Clusters(rng.integers(_STAMPS_PER_MIX, size=count),
                     rng.integers(side, size=count), rng.integers(side, size=count))


def _stamp(det: np.ndarray, stamps: _Stamps, clusters: _Clusters, bits: np.uint8) -> None:
    """Set ``bits`` in ``det`` on every pixel of ``clusters``."""
    if clusters.index.size == 0:
        return
    side = det.shape[0]
    offsets = stamps.offsets[clusters.index]
    ys = clusters.y[:, None] + offsets[..., 0]
    xs = clusters.x[:, None] + offsets[..., 1]
    ok = ((np.arange(offsets.shape[1])[None, :] < stamps.counts[clusters.index][:, None])
          & (ys >= 0) & (ys < side) & (xs >= 0) & (xs < side))
    det[ys[ok], xs[ok]] |= bits


def _stamp_light(light: np.ndarray, stamps: _Stamps, clusters: _Clusters,
                 amplitude: np.ndarray, *, ring: bool) -> None:
    """Add the amplitude of each cluster to its pixels, or with ``ring`` to the pixels around it."""
    if clusters.index.size == 0:
        return
    side = light.shape[0]
    table, counts = ((stamps.ring_offsets, stamps.ring_counts) if ring
                     else (stamps.offsets, stamps.counts))
    offsets = table[clusters.index]
    ys = clusters.y[:, None] + offsets[..., 0]
    xs = clusters.x[:, None] + offsets[..., 1]
    ok = ((np.arange(offsets.shape[1])[None, :] < counts[clusters.index][:, None])
          & (ys >= 0) & (ys < side) & (xs >= 0) & (xs < side))
    values = np.broadcast_to(np.asarray(amplitude, dtype=np.float32)[:, None], ok.shape)
    np.add.at(light, (ys[ok], xs[ok]), values[ok])


def _stamp_one_neighbour(light: np.ndarray, stamps: _Stamps, clusters: _Clusters,
                         amplitude: np.ndarray, rng: np.random.Generator) -> None:
    """Add the amplitude of each cluster to one random pixel of the ring around it."""
    if clusters.index.size == 0:
        return
    side = light.shape[0]
    pick = (rng.random(clusters.index.size) * stamps.ring_counts[clusters.index]).astype(np.intp)
    offsets = stamps.ring_offsets[clusters.index, pick]
    ys = clusters.y + offsets[:, 0]
    xs = clusters.x + offsets[:, 1]
    ok = (ys >= 0) & (ys < side) & (xs >= 0) & (xs < side)
    np.add.at(light, (ys[ok], xs[ok]), np.asarray(amplitude, dtype=np.float32)[ok])


@lru_cache(maxsize=8)
def _centred_grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates relative to the center of ``shape`` (read-only arrays)."""
    height, width = shape
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    y -= (height - 1) / 2
    x -= (width - 1) / 2
    y.setflags(write=False)
    x.setflags(write=False)
    return y, x


@lru_cache(maxsize=8)
def _rotated_grid(shape: tuple[int, int], side: int, theta_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """:func:`_detector_coordinates` without offset (read-only arrays), shared by the exposures of a field."""
    y, x = _centred_grid(shape)
    cos, sin = np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg))
    u = (cos * x + sin * y) / DETECTOR_FACTOR + side / 2
    v = (-sin * x + cos * y) / DETECTOR_FACTOR + side / 2
    u.setflags(write=False)
    v.setflags(write=False)
    return u, v


def _detector_coordinates(
    shape: tuple[int, int], side: int, theta_deg: float, offset: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Detector coordinates ``(u, v)`` of every mosaic pixel center.

    The detector is turned by ``theta_deg`` about the center of the mosaic and shifted by ``offset`` detector
    pixels, the sub-pixel phase of the dither. The centers of detector pixels are whole numbers.
    """
    u, v = _rotated_grid((int(shape[0]), int(shape[1])), int(side), float(theta_deg))
    return u + np.float32(offset[0]), v + np.float32(offset[1])


@dataclass(frozen=True)
class _Stencil:
    """The four detector pixels that each mosaic pixel is interpolated from.

    ``base`` is the flat index of the lower-left one, ``fu`` and ``fv`` are the weights of the upper ones.
    """

    base: np.ndarray
    side: int
    fu: np.ndarray
    fv: np.ndarray

    @classmethod
    def of(cls, shape: tuple[int, int], side: int, theta_deg: float,
           offset: tuple[float, float]) -> _Stencil:
        u, v = _detector_coordinates(shape, side, theta_deg, offset)
        iu = np.clip(np.floor(u).astype(np.intp), 0, side - 2)
        iv = np.clip(np.floor(v).astype(np.intp), 0, side - 2)
        return cls(iv * side + iu, side,
                   np.clip(u - iu, 0.0, 1.0).astype(np.float32),
                   np.clip(v - iv, 0.0, 1.0).astype(np.float32))

    def any_of(self, det: np.ndarray) -> np.ndarray:
        """Bits that are set in any of the four pixels of ``det``, shape ``(side, side)``."""
        flat, b, s = det.reshape(-1), self.base, self.side
        return flat[b] | flat[b + 1] | flat[b + s] | flat[b + s + 1]

    def interpolate(self, plane: np.ndarray) -> np.ndarray:
        """Bilinear interpolation of ``plane``, shape ``(side, side)``."""
        flat, b, s, fu, fv = plane.reshape(-1), self.base, self.side, self.fu, self.fv
        return ((flat[b] * (1 - fu) + flat[b + 1] * fu) * (1 - fv)
                + (flat[b + s] * (1 - fu) + flat[b + s + 1] * fu) * fv)


@njit(nogil=True, cache=True)
def _resample_band(det, bit, light, u0, v0, du, dv, out_bits, out_light):  # pragma: no cover - numba
    """Put one band of one dither on the mosaic grid in a single pass.

    Sets ``bit`` in ``out_bits`` where the stencil touches it in ``det``, and interpolates ``light`` into
    ``out_light``. The grid is ``(u0 + du, v0 + dv)``, as in :class:`_Stencil`.
    """
    side = det.shape[0]
    for y in range(u0.shape[0]):
        for x in range(u0.shape[1]):
            u = u0[y, x] + du
            v = v0[y, x] + dv
            iu = min(max(int(np.floor(u)), 0), side - 2)
            iv = min(max(int(np.floor(v)), 0), side - 2)
            fu = min(max(u - iu, np.float32(0.0)), np.float32(1.0))
            fv = min(max(v - iv, np.float32(0.0)), np.float32(1.0))
            if (det[iv, iu] | det[iv, iu + 1] | det[iv + 1, iu] | det[iv + 1, iu + 1]) & bit:
                out_bits[y, x] |= bit
            out_light[y, x] = ((light[iv, iu] * (1 - fu) + light[iv, iu + 1] * fu) * (1 - fv)
                               + (light[iv + 1, iu] * (1 - fu) + light[iv + 1, iu + 1] * fu) * fv)


@njit(nogil=True, cache=True)
def _median_shift(noise, light, valid, gain, scale, out):  # pragma: no cover - numba
    """How far light moves the median of the valid exposures, for every pixel that has light.

    This is the median of ``noise + gain * light`` minus the median of ``noise``, times ``scale`` at the
    number of valid exposures. Other pixels of ``out`` stay as they are.
    """
    n_exp = noise.shape[0]
    with_light = np.empty(n_exp)
    without = np.empty(n_exp)
    for y in range(noise.shape[1]):
        for x in range(noise.shape[2]):
            n = 0
            lit = False
            for k in range(n_exp):
                if valid[k, y, x]:
                    with_light[n] = noise[k, y, x] + gain * light[k, y, x]
                    without[n] = noise[k, y, x]
                    if light[k, y, x] != 0.0:
                        lit = True
                    n += 1
            if not lit:
                continue
            for i in range(1, n):          # insertion sort, in place
                a, b = with_light[i], without[i]
                j = i - 1
                while j >= 0 and with_light[j] > a:
                    with_light[j + 1] = with_light[j]
                    j -= 1
                with_light[j + 1] = a
                j = i - 1
                while j >= 0 and without[j] > b:
                    without[j + 1] = without[j]
                    j -= 1
                without[j + 1] = b
            lo, hi = (n - 1) // 2, n // 2
            out[y, x] = (0.5 * (with_light[lo] + with_light[hi])
                         - 0.5 * (without[lo] + without[hi])) * scale[n]


def _detector_side(shape: tuple[int, int]) -> int:
    return int(np.ceil(np.hypot(*shape) / DETECTOR_FACTOR)) + 6


def stencil_to_mosaic(
    det: np.ndarray,
    shape: tuple[int, int],
    *,
    theta_deg: float,
    offset: tuple[float, float],
) -> np.ndarray:
    """Put a detector mask on the mosaic grid, spread as bilinear resampling spreads it.

    Parameters
    ----------
    det : ndarray of int or bool, shape (side, side)
        Mask on the 0.30 arcsec detector grid, with one bit per band.
    shape : tuple of int
        ``(H, W)`` of the mosaic.
    theta_deg : float
        Rotation of the detector about the center of the mosaic, in degrees.
    offset : tuple of float
        Shift of the detector in detector pixels.

    Returns
    -------
    ndarray, shape (H, W)
        Every bit that is set in one of the four detector pixels of the interpolation. Same dtype as ``det``.
    """
    return _Stencil.of((int(shape[0]), int(shape[1])), det.shape[0], theta_deg, offset).any_of(det)


def bilinear_to_mosaic(
    light: np.ndarray,
    shape: tuple[int, int],
    *,
    theta_deg: float,
    offset: tuple[float, float],
) -> np.ndarray:
    """Put light on the detector grid onto the mosaic grid by bilinear interpolation.

    Parameters
    ----------
    light : ndarray, shape (..., side, side)
        Light on the 0.30 arcsec detector grid.
    shape : tuple of int
        ``(H, W)`` of the mosaic.
    theta_deg, offset
        Position of the detector, as in :func:`stencil_to_mosaic`.

    Returns
    -------
    ndarray, shape (..., H, W)
        Surface brightness is kept: one lit detector pixel becomes a rotated pyramid six mosaic pixels across,
        with its value at the peak.
    """
    stencil = _Stencil.of((int(shape[0]), int(shape[1])), light.shape[-1], theta_deg, offset)
    if light.ndim == 2:
        return stencil.interpolate(light)
    return np.stack([stencil.interpolate(plane) for plane in light.reshape(-1, *light.shape[-2:])]
                    ).reshape(light.shape[:-2] + stencil.base.shape)


@lru_cache(maxsize=1)
def _exposure_pixel_std() -> float:
    """Single-pixel scatter of the unit detector noise of one exposure on the mosaic grid.

    Persistence light is drawn in this unit.
    """
    layers = _resampled_exposures((384, 384), DETECTOR_FACTOR, 16, np.random.default_rng(20261203))
    return float(layers.std())


def _median_combined_light(light: np.ndarray, valid: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """What the light of single exposures adds to the median stack.

    ``light`` has shape ``(N, H, W)``, in units of the pixel noise of one exposure. The result is in units of
    the noise level of the stack (its MER RMS map). It is the median of the exposure ``noise`` plus the light,
    minus the median of the noise alone, scaled like
    :func:`~euclid_polish.sky.observation.noise.dithered_unit_noise`. With one or two exposures the median is
    the mean and this is exact. With more it depends on the drawn noise and has the right spread.
    """
    n = light.shape[0]
    scale = np.zeros(n + 1)
    for count in range(1, n + 1):
        scale[count] = np.sqrt(count) / (DETECTOR_FACTOR * _median_stack_scale(DETECTOR_FACTOR, count))
    out = np.zeros(light.shape[1:], np.float32)
    _median_shift(noise, light, valid, _exposure_pixel_std(), scale, out)
    return out


def blank_where_all_invalid(exposures, coverage: np.ndarray) -> np.ndarray:
    """Bits that are set in every exposure that covers a pixel.

    Parameters
    ----------
    exposures : iterable of ndarray of uint8, shape (H, W)
        Invalid bits of every exposure on the mosaic grid, one bit per band.
    coverage : ndarray of int, shape (H, W)
        Number of exposures per pixel. Exposure ``k`` covers the pixels with ``coverage > k``.

    Returns
    -------
    ndarray of uint8, shape (H, W)
        Pixels without any exposure are 0, because sky outside the survey is not modeled here.
    """
    coverage = np.asarray(coverage)
    blank = np.where(coverage > 0, _ALL, np.uint8(0)).astype(np.uint8)
    for k, bits in enumerate(exposures):
        blank &= np.where(coverage > k, np.asarray(bits, dtype=np.uint8), _ALL)
    return blank


def draw_coverage_map(
    shape: tuple[int, int],
    n_exposures: int,
    rng: np.random.Generator,
    *,
    theta_deg: float,
) -> np.ndarray:
    """Draw the number of exposures over every pixel of a field.

    Edges of detectors cross a field as straight seams along the detector axes, at the rate
    :data:`SEAM_RATE_PER_PIXEL`. Beyond a seam the number is one higher or one lower.

    Parameters
    ----------
    shape : tuple of int
        ``(H, W)`` of the mosaic.
    n_exposures : int
        Number of exposures without seams.
    rng : numpy.random.Generator
        Random source.
    theta_deg : float
        Rotation of the detector, in degrees.

    Returns
    -------
    ndarray of int8, shape (H, W)
        At least 1 everywhere.
    """
    y, x = _centred_grid((int(shape[0]), int(shape[1])))
    coverage = np.full(y.shape, int(n_exposures), dtype=np.int16)
    diagonal = float(np.hypot(*y.shape))
    for _ in range(int(rng.poisson(SEAM_RATE_PER_PIXEL * diagonal))):
        angle = np.radians(theta_deg + 90.0 * int(rng.integers(2)))
        across = -np.sin(angle) * x + np.cos(angle) * y
        side = 1.0 if rng.random() < 0.5 else -1.0
        step = 1 if rng.random() < 0.5 else -1
        coverage += step * (side * (across - rng.uniform(-0.5, 0.5) * diagonal) > 0).astype(np.int16)
    return np.maximum(coverage, 1).astype(np.int8)


class BlankPixelModel:
    """Draws the blank pixels of a field at the rates of one release.

    Parameters
    ----------
    release : str
        One of :func:`blank_pixel_releases`.

    Attributes
    ----------
    release : str
        The release.
    params : dict
        Its block of ``blank_pixel_params.json``.

    Raises
    ------
    ValueError
        If the release is unknown.
    """

    def __init__(self, release: str) -> None:
        params = _all_params()
        if release not in blank_pixel_releases():
            raise ValueError(
                f"unknown blank-pixel release {release!r}; "
                f"choose from {blank_pixel_releases()}"
            )
        self.release = str(release)
        self.params = params[release]
        p = self.params
        # Fixed seeds: the libraries are part of the model, not of a draw.
        self._persistence = _Stamps(p["persistence_cluster_shapes"], seed=20261122)
        self._cosmic = _Stamps(p["cosmic_shapes"], seed=20261123)
        self._other = _Stamps(p["other_shapes"], seed=20261124)
        self._band_widths = np.asarray(p["band_widths"], dtype=np.float64)
        self._tilts = np.asarray(p["band_tilts_deg"], dtype=np.float64)
        self._tilt_p = np.asarray(p["band_tilt_probabilities"], dtype=np.float64)
        self._count_cdf = np.cumsum(p["exposure_count_shares"]) / np.sum(p["exposure_count_shares"])
        # Half the cores are blank at the level under four exposures: the
        # faintest of four exposure draws sits one sigma below the median.
        # A 0.30" detector pixel averages the star's peak down by
        # ``nisp_detector_peak_share``.
        dim = np.exp(-float(p["core_sigma_exposure"]))
        self._core_threshold = {
            band: float(p["star_core_level_e"][band]) * dim
            * (float(p["nisp_detector_peak_share"]) if band in BLANK_BAND_NAMES else 1.0)
            for band in BAND_NAMES
        }
        self._vis_growth = self._disc(int(p["vis_core_growth_px"]))
        sigma, shared = float(p["persistence_activity_sigma"]), float(p["persistence_activity_shared"])
        self._sigma_field = sigma * np.sqrt(shared)
        self._sigma_exposure = sigma * np.sqrt(1.0 - shared)
        #: Persistence light and the per-band detector shift (None: the
        #: release masks persistence only, with one grid for Y, J and H).
        self._light = p.get("persistence_light")
        self._shift = p.get("band_shift")

    @property
    def has_light(self) -> bool:
        """Whether the release adds persistence light to the NISP bands."""
        return self._light is not None

    # ------------------------------------------------------------------ #
    def exposure_count(self, depth_quantile: float) -> int:
        """Number of NISP exposures over a scene of a given depth.

        Parameters
        ----------
        depth_quantile : float
            Place of the scene among all sky positions, from the shallowest (0) to the deepest (1).

        Returns
        -------
        int
            The count at that quantile of the measured shares of the sky area.
        """
        q = min(max(float(depth_quantile), 0.0), 1.0)
        return int(min(np.searchsorted(self._count_cdf, q, side="right"), len(self._count_cdf) - 1)) + 1

    def star_core_level_e(self, band: str) -> float:
        """Peak at which four exposures lose half of the star cores of ``band``, in electrons per LR pixel."""
        return float(self.params["star_core_level_e"][band])

    def extended_level_e(self, band: str) -> float:
        """Level above which smooth galaxy light of ``band`` is blank, in electrons per LR pixel."""
        return float(self.params["extended_level_e"][band])

    @staticmethod
    def _disc(radius: int) -> np.ndarray:
        y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
        return (y * y + x * x) <= radius * radius

    def core_exposure_bits(
        self,
        trigger: np.ndarray,
        star_trigger: np.ndarray | None,
        n_exposures: int,
        rng: np.random.Generator,
        *,
        theta_deg: float = 0.0,
    ) -> list:
        """Draw where bright cores are invalid in every exposure.

        A NISP exposure sees the scene through its own rotated and shifted 0.30 arcsec pixels, each the mean
        of the mosaic pixels it holds. Where stars give at least half of the light, the peak pixel of a source
        is invalid once its value passes the star-core level, with a random factor per source and one per
        exposure. Its four neighbors go with it. Other pixels are invalid only ``core_saturation_factor``
        times higher, as real cores grow from 80 to 170 mosaic pixels over a factor of ten in brightness.
        Galaxy light is invalid above its own level, pixel by pixel and without scatter. In VIS the same
        happens on the mosaic pixels, and cores grow by a small disc.

        Parameters
        ----------
        trigger : ndarray, shape (H, W, 4), electrons per LR pixel
            The scene before noise, bands as in :data:`BAND_NAMES`.
        star_trigger : ndarray, shape (H, W, 4), or None
            The part of it that comes from stars. None counts all light as stars.
        n_exposures : int
            Number of exposures.
        rng : numpy.random.Generator
            Random source. Nothing is drawn if no pixel is bright enough.
        theta_deg : float, optional
            Rotation of the detector, in degrees.

        Returns
        -------
        list of ndarray of uint8, shape (H, W)
            Invalid bits of every exposure; bit ``k`` is band ``k`` of :data:`BAND_NAMES`.
        """
        trigger = np.asarray(trigger, dtype=np.float32)
        stars = None if star_trigger is None else np.asarray(star_trigger, dtype=np.float32)
        shape = trigger.shape[:2]
        empty = [np.zeros(shape, dtype=np.uint8) for _ in range(int(n_exposures))]
        bright = []
        candidate = np.zeros(shape, dtype=bool)
        for k, band in enumerate(BAND_NAMES):
            level = min(_CORE_CANDIDATE_SHARE * self._core_threshold[band], self.extended_level_e(band))
            bright.append(trigger[..., k] >= level)
            candidate |= bright[-1]
        if not candidate.any():
            return empty
        sources, count = label(candidate)
        p = self.params
        side = _detector_side(shape)
        source_scatter = np.exp(rng.normal(0.0, float(p["core_sigma_source"]), count + 1))
        out = []
        for bits in empty:
            exposure_scatter = np.exp(rng.normal(0.0, float(p["core_sigma_exposure"]), count + 1))
            scatter = (source_scatter * exposure_scatter)[sources].astype(np.float32)
            offset = rng.uniform(-1.0, 1.0, 2)
            u, v = _detector_coordinates(shape, side, theta_deg, offset)
            # The detector pixel holding each mosaic pixel, and how many it holds.
            held = (np.clip(np.rint(v).astype(np.intp), 0, side - 1) * side
                    + np.clip(np.rint(u).astype(np.intp), 0, side - 1)).ravel()
            holds = np.maximum(np.bincount(held, minlength=side * side), 1)

            def seen_by_detector(plane: np.ndarray, held=held, holds=holds) -> np.ndarray:
                total = np.bincount(held, weights=plane.ravel(), minlength=side * side)
                return (total / holds).reshape(side, side)

            for k, band in enumerate(BAND_NAMES):
                if not bright[k].any():
                    continue
                plane = trigger[..., k]
                if band in BLANK_BAND_NAMES:
                    seen = seen_by_detector(plane)
                    dominated = (np.ones(seen.shape, dtype=bool) if stars is None
                                 else seen_by_detector(stars[..., k]) >= 0.5 * seen)
                    scaled = np.where(dominated, seen_by_detector(plane * scatter), 0.0)
                    level = self._core_threshold[band]
                    # The star's peak pixel goes first; its neighbors join it as
                    # pixels of their own only once they are truly saturated.
                    star = ((scaled >= level) & (scaled >= maximum_filter(scaled, size=3))) | (
                        scaled >= float(p["core_saturation_factor"]) * level)
                    galaxy = ~dominated & (seen >= self.extended_level_e(band))
                    det = binary_dilation(star, structure=_PLUS) | galaxy
                    invalid = stencil_to_mosaic(det, shape, theta_deg=theta_deg, offset=offset)
                else:
                    dominated = np.ones(shape, dtype=bool) if stars is None else stars[..., k] >= 0.5 * plane
                    star = dominated & (plane * scatter >= self._core_threshold[band])
                    invalid = (binary_dilation(star, structure=self._vis_growth)
                               | (~dominated & (plane >= self.extended_level_e(band))))
                bits[invalid] |= _BIT[band]
            out.append(bits)
        return out

    def _tilt(self, rng: np.random.Generator) -> float:
        return float(rng.choice(self._tilts, p=self._tilt_p)
                     + rng.normal(0.0, float(self.params["band_tilt_jitter_deg"])))

    def _band_count(self, mean: float, rng: np.random.Generator) -> int:
        k = float(self.params["band_gamma_k"])
        return int(rng.poisson(mean * rng.gamma(k, 1.0 / k)))

    def _chain_keep(self, k: int) -> float:
        p = self.params
        return float(p["persistence_keep_j_to_h"] if k == 1 else p["persistence_keep_h_to_y"])

    def _amplitudes(self, n: int, median_key: str, sigma_key: str,
                    rng: np.random.Generator) -> np.ndarray:
        light = self._light
        return (float(light[median_key])
                * np.exp(rng.normal(0.0, float(light[sigma_key]), n))).astype(np.float32)

    def _detector_bits(self, side: int, activity: float, rng: np.random.Generator,
                       light: np.ndarray | None = None) -> np.ndarray:
        """Invalid bits of one dither, its Y, J and H exposures, on a patch of the detector.

        The persistence light of the dither is added to ``light``, if given: shape ``(3, side, side)``, bands
        as in :data:`BLANK_BAND_NAMES`, in units of the noise of one exposure per mosaic pixel.
        """
        p = self.params
        det = np.zeros((side, side), dtype=np.uint8)
        # Persistence clusters: from band to band some drop out and new ones appear.
        density = float(p["persistence_cluster_density"]) * activity
        clusters = _draw_clusters(side, density, rng)
        for k, band in enumerate(_CHAIN):
            if k:
                keep = self._chain_keep(k)
                clusters = clusters.kept(rng.random(clusters.index.size) < keep).joined(
                    _draw_clusters(side, density * (1.0 - keep), rng))
            _stamp(det, self._persistence, clusters, _BIT[band])
            if light is not None:
                plane = light[BLANK_BAND_NAMES.index(band)]
                # The masked cluster's faint halo, and now and then one
                # bright neighbor the mask missed.
                _stamp_light(plane, self._persistence, clusters,
                             self._amplitudes(clusters.index.size, "halo_median", "halo_log_sigma", rng),
                             ring=True)
                bright = clusters.kept(rng.random(clusters.index.size) < float(self._light["bright_share"]))
                _stamp_one_neighbour(plane, self._persistence, bright,
                                     self._amplitudes(bright.index.size, "bright_median",
                                                      "bright_log_sigma", rng), rng)
        if light is not None:
            # Persistence that never reaches the mask: faint clusters of light,
            # shared from band to band like the masked ones.
            faint_density = float(self._light["faint_density"]) * activity
            faint = _draw_clusters(side, faint_density, rng)
            for k, band in enumerate(_CHAIN):
                if k:
                    keep = self._chain_keep(k)
                    faint = faint.kept(rng.random(faint.index.size) < keep).joined(
                        _draw_clusters(side, faint_density * (1.0 - keep), rng))
                _stamp_light(light[BLANK_BAND_NAMES.index(band)], self._persistence, faint,
                             self._amplitudes(faint.index.size, "faint_median", "faint_log_sigma", rng),
                             ring=False)
        for band in BLANK_BAND_NAMES:
            _stamp(det, self._cosmic,
                   _draw_clusters(side, float(p["cosmic_density"][band]), rng), _BIT[band])
        _stamp(det, self._other, _draw_clusters(side, float(p["other_density"]), rng), _NISP)
        # Persistence bands of sources elsewhere on the detector: random on the sky.
        length = float(p["band_length"])
        rate = float(p["band_rate"]) * (1.0 - float(p["sky_band_share"]))
        count = self._band_count(rate * side * (side + length) / length, rng)
        if count:
            v, u = _centred_grid((side, side))
            for _ in range(count):
                tilt = np.radians(self._tilt(rng))
                du = u - rng.uniform(-(side + length) / 2, (side + length) / 2)
                dv = v - rng.uniform(-side / 2, side / 2)
                along = du * np.cos(tilt) + dv * np.sin(tilt)
                across = -du * np.sin(tilt) + dv * np.cos(tilt)
                width = float(rng.choice(self._band_widths))
                det[(np.abs(across) <= width / 2) & (np.abs(along) <= length / 2)] |= _NISP
        return det

    def _sky_bands(self, shape: tuple[int, int], theta_deg: float, rng: np.random.Generator) -> list:
        """Persistence bands of sources at fixed places on the sky.

        Every exposure lays its own band through such a place, so they overlap in the mosaic and leave the
        long blank slivers seen with three or more exposures. Returns ``(x, y, width)`` in mosaic pixels
        relative to the center.
        """
        p = self.params
        extent = float(np.hypot(*shape))
        length = float(p["band_length"]) * DETECTOR_FACTOR
        rate = float(p["band_rate"]) / DETECTOR_FACTOR * float(p["sky_band_share"])
        cos, sin = np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg))
        anchors = []
        for _ in range(self._band_count(rate * extent * (extent + length) / length, rng)):
            along = rng.uniform(-(extent + length) / 2, (extent + length) / 2)
            across = rng.uniform(-extent / 2, extent / 2)
            width = DETECTOR_FACTOR * float(rng.choice(self._band_widths)) + DETECTOR_FACTOR
            anchors.append((along * cos - across * sin, along * sin + across * cos, width))
        return anchors

    def _sky_band_mask(self, shape, theta_deg: float, anchors: list,
                       rng: np.random.Generator) -> np.ndarray | None:
        if not anchors:
            return None
        y, x = _centred_grid(shape)
        length = float(self.params["band_length"]) * DETECTOR_FACTOR
        mask = np.zeros(shape, dtype=bool)
        for ax, ay, width in anchors:
            angle = np.radians(theta_deg + self._tilt(rng))
            # The trace lies to one side of its source.
            shift = (0.3 if rng.random() < 0.5 else -0.3) * length
            dx, dy = x - ax, y - ay
            along = dx * np.cos(angle) + dy * np.sin(angle) - shift
            across = -dx * np.sin(angle) + dy * np.cos(angle)
            mask |= (np.abs(across) <= width / 2) & (np.abs(along) <= length / 2)
        return mask

    def band_shifts(self, rng: np.random.Generator) -> np.ndarray | None:
        """Draw how far the detector grids of Y, J and H lie apart in one field.

        Parameters
        ----------
        rng : numpy.random.Generator
            Random source.

        Returns
        -------
        ndarray, shape (3, 2), or None
            Offsets in detector pixels, bands as in :data:`BLANK_BAND_NAMES`. J is at the origin, H one step
            away, and Y a second step that turns by about 40 degrees. None if the release has one grid for all
            bands.
        """
        if self._shift is None:
            return None
        shift = self._shift
        angle = rng.uniform(0.0, 2.0 * np.pi)
        step_h = rng.uniform(*shift["j_to_h_det_px"]) * np.array([np.cos(angle), np.sin(angle)])
        # The second step turns the same way in every field.
        angle += np.radians(rng.normal(float(shift["turn_deg"]), float(shift["turn_sd_deg"])))
        step_y = rng.uniform(*shift["h_to_y_det_px"]) * np.array([np.cos(angle), np.sin(angle)])
        shifts = np.zeros((len(BLANK_BAND_NAMES), 2))
        shifts[BLANK_BAND_NAMES.index("H_E")] = step_h
        shifts[BLANK_BAND_NAMES.index("Y_E")] = step_h + step_y
        return shifts

    def _exposure(
        self,
        shape: tuple[int, int],
        rng: np.random.Generator,
        *,
        theta_deg: float,
        activity: float,
        anchors: list | None,
        shifts: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Invalid bits of one dither on the mosaic grid, and its light ``(3, H, W)`` or None."""
        side = _detector_side(shape)
        light = np.zeros((len(BLANK_BAND_NAMES), side, side), np.float32) if self.has_light else None
        det = self._detector_bits(side, activity, rng, light)
        offset = rng.uniform(-1.0, 1.0, 2)
        if shifts is None:
            bits = stencil_to_mosaic(det, shape, theta_deg=theta_deg, offset=offset)
            mosaic_light = (None if light is None
                            else bilinear_to_mosaic(light, shape, theta_deg=theta_deg, offset=offset))
        else:
            bits = np.zeros(shape, np.uint8)
            mosaic_light = np.zeros((len(BLANK_BAND_NAMES),) + shape, np.float32)
            dark = np.zeros((side, side), np.float32)
            u0, v0 = _rotated_grid(shape, side, float(theta_deg))
            for k, band in enumerate(BLANK_BAND_NAMES):
                _resample_band(det, _BIT[band], dark if light is None else light[k], u0, v0,
                               np.float32(offset[0] + shifts[k, 0]), np.float32(offset[1] + shifts[k, 1]),
                               bits, mosaic_light[k])
            if light is None:
                mosaic_light = None
        sky = self._sky_band_mask(shape, theta_deg, anchors or [], rng)
        if sky is not None:
            bits[sky] |= _NISP
        return bits, mosaic_light

    def exposure_bits(
        self,
        shape: tuple[int, int],
        rng: np.random.Generator,
        *,
        theta_deg: float,
        activity: float = 1.0,
        anchors: list | None = None,
        shifts: np.ndarray | None = None,
    ) -> np.ndarray:
        """Draw the invalid pixels of one dither on the mosaic grid, without star cores.

        Parameters
        ----------
        shape : tuple of int
            ``(H, W)`` of the mosaic.
        rng : numpy.random.Generator
            Random source.
        theta_deg : float
            Rotation of the detector, in degrees.
        activity : float, optional
            Factor on the density of persistence clusters.
        anchors : list of tuple, optional
            Persistence bands at fixed places, ``(x, y, width)`` in mosaic pixels from the center.
        shifts : ndarray, shape (3, 2), optional
            Offsets of the bands from :meth:`band_shifts`.

        Returns
        -------
        ndarray of uint8, shape (H, W)
            Bit ``k`` is band ``k`` of :data:`BAND_NAMES`. VIS is never set.
        """
        shape = (int(shape[0]), int(shape[1]))
        return self._exposure(shape, rng, theta_deg=theta_deg, activity=activity,
                              anchors=anchors, shifts=shifts)[0]

    def blank_mask(
        self,
        coverage: np.ndarray,
        rng: np.random.Generator,
        *,
        theta_deg: float | None = None,
        trigger: np.ndarray | None = None,
        star_trigger: np.ndarray | None = None,
    ) -> np.ndarray:
        """Draw the blank pixels of a field. The same as :meth:`blank_and_light`, without the light.

        Returns
        -------
        ndarray of bool, shape (H, W, 4)
            Bands as in :data:`BAND_NAMES`.
        """
        return self.blank_and_light(coverage, rng, theta_deg=theta_deg, trigger=trigger,
                                    star_trigger=star_trigger)[0]

    def blank_and_light(
        self,
        coverage: np.ndarray,
        rng: np.random.Generator,
        *,
        theta_deg: float | None = None,
        trigger: np.ndarray | None = None,
        star_trigger: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Draw the blank pixels of a field and its persistence light.

        Parameters
        ----------
        coverage : ndarray of int, shape (H, W)
            Number of exposures per pixel.
        rng : numpy.random.Generator
            Random source.
        theta_deg : float, optional
            Rotation of the detector, in degrees. Default: random.
        trigger, star_trigger : ndarray, shape (H, W, 4), electrons per LR pixel, optional
            The scene before noise and its stars, see :meth:`core_exposure_bits`. Without ``trigger`` no star
            core is blank.

        Returns
        -------
        blank : ndarray of bool, shape (H, W, 4)
            Bands as in :data:`BAND_NAMES`.
        light : ndarray, shape (H, W, 4), float32, or None
            What persistence adds to the median stack, in units of the noise level of each band (its MER RMS
            map). 0 in VIS and on blank pixels. None if the release has no light.
        """
        coverage = np.asarray(coverage)
        shape = (int(coverage.shape[0]), int(coverage.shape[1]))
        count = int(coverage.max())
        theta = float(rng.uniform(0.0, 360.0)) if theta_deg is None else float(theta_deg)
        field_activity = float(np.exp(rng.normal(0.0, self._sigma_field)))
        anchors = self._sky_bands(shape, theta, rng)
        shifts = self.band_shifts(rng)
        cores = (self.core_exposure_bits(trigger, star_trigger, count, rng, theta_deg=theta)
                 if trigger is not None else [None] * count)
        lights: list[np.ndarray] = []
        valids: list[np.ndarray] = []

        def exposures():
            for k, core in enumerate(cores):
                bits, light = self._exposure(
                    shape, rng, theta_deg=theta, anchors=anchors, shifts=shifts,
                    activity=field_activity * float(np.exp(rng.normal(0.0, self._sigma_exposure))),
                )
                bits = bits | (0 if core is None else core)
                if light is not None:
                    lights.append(light)
                    valids.append(np.stack([(coverage > k) & ((bits & _BIT[band]) == 0)
                                            for band in BLANK_BAND_NAMES]))
                yield bits

        bits = blank_where_all_invalid(exposures(), coverage)
        blank = np.stack([(bits & _BIT[band]) > 0 for band in BAND_NAMES], axis=-1)
        if not self.has_light:
            return blank, None
        light = np.zeros(shape + (len(BAND_NAMES),), np.float32)
        # One stack of fresh exposure noise serves the three bands, each
        # pairing it with its exposures in a different order.
        noise = _resampled_exposures(shape, DETECTOR_FACTOR, len(lights), rng)
        for b, band in enumerate(BLANK_BAND_NAMES):
            order = np.roll(np.arange(len(lights)), b)
            light[..., BAND_NAMES.index(band)] = _median_combined_light(
                np.stack([lights[k][b] for k in order]), np.stack([valids[k][b] for k in order]), noise)
        light[blank] = 0.0
        return blank, light

    def draw(
        self,
        shape: tuple[int, int],
        depth_quantile: float,
        rng: np.random.Generator,
        *,
        trigger: np.ndarray | None = None,
        star_trigger: np.ndarray | None = None,
    ) -> np.ndarray:
        """Draw the blank pixels of a scene. The same as :meth:`draw_with_light`, without the light.

        Returns
        -------
        ndarray of bool, shape (H, W, 4)
            Bands as in :data:`BAND_NAMES`.
        """
        return self.draw_with_light(shape, depth_quantile, rng, trigger=trigger,
                                    star_trigger=star_trigger)[0]

    def draw_with_light(
        self,
        shape: tuple[int, int],
        depth_quantile: float,
        rng: np.random.Generator,
        *,
        trigger: np.ndarray | None = None,
        star_trigger: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, int]:
        """Draw the blank pixels, the persistence light and the number of exposures of a scene.

        Parameters
        ----------
        shape : tuple of int
            ``(H, W)`` of the mosaic.
        depth_quantile : float
            Place of the scene among all sky positions, from the shallowest (0) to the deepest (1). It sets
            the number of exposures, see :meth:`exposure_count`.
        rng : numpy.random.Generator
            Random source.
        trigger, star_trigger : ndarray, shape (H, W, 4), electrons per LR pixel, optional
            The scene before noise and its stars, see :meth:`core_exposure_bits`.

        Returns
        -------
        blank : ndarray of bool, shape (H, W, 4)
            Bands as in :data:`BAND_NAMES`.
        light : ndarray, shape (H, W, 4), float32, or None
            As from :meth:`blank_and_light`.
        n_exposures : int
            Number of exposures without the steps at detector seams.
        """
        theta = float(rng.uniform(0.0, 360.0))
        n_exposures = self.exposure_count(depth_quantile)
        coverage = draw_coverage_map(shape, n_exposures, rng, theta_deg=theta)
        blank, light = self.blank_and_light(coverage, rng, theta_deg=theta, trigger=trigger,
                                            star_trigger=star_trigger)
        return blank, light, n_exposures
