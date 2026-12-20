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
from collections.abc import Iterable, Iterator, Sequence
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from euclid_polish.sky.observation.detector_grid import (
    BAND_BIT,
    BAND_NAMES,
    DETECTOR_FACTOR,
    NISP_BAND_NAMES,
    bilinear_to_mosaic,
    centered_grid,
    detector_side,
    resample_band,
    rotated_grid,
    stencil_to_mosaic,
)
from euclid_polish.sky.observation.invalid_clusters import ClusterLibrary, Clusters
from euclid_polish.sky.observation.noise import resampled_exposures
from euclid_polish.sky.observation.persistence_light import median_combined_light
from euclid_polish.sky.observation.star_cores import StarCores

#: Detector edges crossing a field, per mosaic pixel of its diagonal. Of real
#: DR1 fields, 54% of 25.5" crops and 19% of 64" windows hold a single
#: exposure count: a Poisson count of mean 0.62 and 1.66 for diagonals of 360
#: and 905 pixels.
SEAM_RATE_PER_PIXEL = 1.75e-3

#: Bands that get persistence, cosmic-ray and bad-pixel blanks.
BLANK_BAND_NAMES = NISP_BAND_NAMES

_ALL = np.uint8((1 << len(BAND_NAMES)) - 1)
_NISP = np.uint8(sum(int(BAND_BIT[name]) for name in BLANK_BAND_NAMES))
_PARAMS_PATH = Path(__file__).with_name("blank_pixel_params.json")


@lru_cache(maxsize=1)
def _all_params() -> dict:
    with open(_PARAMS_PATH, encoding="utf-8") as handle:
        return json.load(handle)


class SkyBand(NamedTuple):
    """A persistence band at a fixed place on the sky.

    ``x`` and ``y`` are mosaic pixels from the center of the field, and ``width`` is in mosaic pixels.
    """

    x: float
    y: float
    width: float


def blank_pixel_releases() -> tuple[str, ...]:
    """Names of the releases with fitted rates.

    Returns
    -------
    tuple of str
        Values for :class:`BlankPixelModel` and for the setting ``blank_pixels``.
    """
    return tuple(key for key in _all_params() if not key.startswith("_"))


def blank_where_all_invalid(exposures: Iterable[np.ndarray], coverage: np.ndarray) -> np.ndarray:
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
    y, x = centered_grid((int(shape[0]), int(shape[1])))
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
        self._persistence = ClusterLibrary(p["persistence_cluster_shapes"], seed=20261122)
        self._cosmic = ClusterLibrary(p["cosmic_shapes"], seed=20261123)
        self._other = ClusterLibrary(p["other_shapes"], seed=20261124)
        self._band_widths = np.asarray(p["band_widths"], dtype=np.float64)
        self._tilts = np.asarray(p["band_tilts_deg"], dtype=np.float64)
        self._tilt_p = np.asarray(p["band_tilt_probabilities"], dtype=np.float64)
        self._count_cdf = np.cumsum(p["exposure_count_shares"]) / np.sum(p["exposure_count_shares"])
        self._star_cores = StarCores(p)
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

    def core_exposure_bits(
        self,
        trigger: np.ndarray,
        star_trigger: np.ndarray | None,
        n_exposures: int,
        rng: np.random.Generator,
        *,
        theta_deg: float = 0.0,
    ) -> list[np.ndarray]:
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
        return self._star_cores.exposure_bits(trigger, star_trigger, n_exposures, rng, theta_deg=theta_deg)

    def _tilt(self, rng: np.random.Generator) -> float:
        return float(rng.choice(self._tilts, p=self._tilt_p)
                     + rng.normal(0.0, float(self.params["band_tilt_jitter_deg"])))

    def _band_count(self, mean: float, rng: np.random.Generator) -> int:
        k = float(self.params["band_gamma_k"])
        return int(rng.poisson(mean * rng.gamma(k, 1.0 / k)))

    def _clusters_by_band(
        self, side: int, density: float, rng: np.random.Generator,
    ) -> Iterator[tuple[str, Clusters]]:
        """Draw the persistence clusters of J, H and Y. Some drop out and new ones appear between bands."""
        clusters = Clusters.draw(side, density, rng)
        yield "J_E", clusters
        for band, share in (("H_E", "persistence_keep_j_to_h"), ("Y_E", "persistence_keep_h_to_y")):
            keep = float(self.params[share])
            clusters = clusters.kept(rng.random(len(clusters)) < keep).joined(
                Clusters.draw(side, density * (1.0 - keep), rng))
            yield band, clusters

    def _detector_bits(self, side: int, activity: float, rng: np.random.Generator,
                       light: np.ndarray | None) -> np.ndarray:
        """Invalid bits of one dither, its Y, J and H exposures, on a patch of the detector.

        The persistence light of the dither is added to ``light``, if given: shape ``(3, side, side)``, bands
        as in :data:`BLANK_BAND_NAMES`, in units of the noise of one exposure per mosaic pixel.
        """
        p = self.params
        det = np.zeros((side, side), dtype=np.uint8)
        density = float(p["persistence_cluster_density"]) * activity
        for band, clusters in self._clusters_by_band(side, density, rng):
            self._persistence.mark(det, clusters, BAND_BIT[band])
            if light is not None:
                self._add_light_next_to(clusters, light[BLANK_BAND_NAMES.index(band)], rng)
        if light is not None:
            # Persistence that never reaches the mask: faint clusters of light,
            # shared from band to band like the masked ones.
            faint_density = float(self._light["faint_density"]) * activity
            for band, faint in self._clusters_by_band(side, faint_density, rng):
                self._persistence.add_light(light[BLANK_BAND_NAMES.index(band)], faint,
                                            self._amplitudes("faint", len(faint), rng))
        for band in BLANK_BAND_NAMES:
            self._cosmic.mark(det, Clusters.draw(side, float(p["cosmic_density"][band]), rng), BAND_BIT[band])
        self._other.mark(det, Clusters.draw(side, float(p["other_density"]), rng), _NISP)
        self._mark_dispersion_bands(det, rng)
        return det

    def _add_light_next_to(self, masked: Clusters, plane: np.ndarray, rng: np.random.Generator) -> None:
        """Add the faint halo of masked clusters, and now and then a bright neighbor that the mask missed."""
        self._persistence.add_light_around(plane, masked, self._amplitudes("halo", len(masked), rng))
        bright = masked.kept(rng.random(len(masked)) < float(self._light["bright_share"]))
        self._persistence.add_light_beside(plane, bright, self._amplitudes("bright", len(bright), rng), rng)

    def _amplitudes(self, kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``n`` amplitudes of the ``"halo"``, ``"bright"`` or ``"faint"`` light."""
        median, sigma = float(self._light[f"{kind}_median"]), float(self._light[f"{kind}_log_sigma"])
        return (median * np.exp(rng.normal(0.0, sigma, n))).astype(np.float32)

    def _mark_dispersion_bands(self, det: np.ndarray, rng: np.random.Generator) -> None:
        """Mark persistence bands of sources elsewhere on the detector: random places on the sky."""
        p = self.params
        side = det.shape[0]
        length = float(p["band_length"])
        rate = float(p["band_rate"]) * (1.0 - float(p["sky_band_share"]))
        v, u = centered_grid((side, side))
        for _ in range(self._band_count(rate * side * (side + length) / length, rng)):
            tilt = np.radians(self._tilt(rng))
            du = u - rng.uniform(-(side + length) / 2, (side + length) / 2)
            dv = v - rng.uniform(-side / 2, side / 2)
            along = du * np.cos(tilt) + dv * np.sin(tilt)
            across = -du * np.sin(tilt) + dv * np.cos(tilt)
            width = float(rng.choice(self._band_widths))
            det[(np.abs(across) <= width / 2) & (np.abs(along) <= length / 2)] |= _NISP

    def _sky_bands(self, shape: tuple[int, int], theta_deg: float,
                   rng: np.random.Generator) -> list[SkyBand]:
        """Persistence bands of sources at fixed places on the sky.

        Every exposure lays its own band through such a place, so they overlap in the mosaic and leave the
        long blank slivers seen with three or more exposures.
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
            anchors.append(SkyBand(along * cos - across * sin, along * sin + across * cos, width))
        return anchors

    def _sky_band_mask(self, shape: tuple[int, int], theta_deg: float, anchors: Sequence[SkyBand],
                       rng: np.random.Generator) -> np.ndarray | None:
        if not anchors:
            return None
        y, x = centered_grid(shape)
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
        anchors: Sequence[SkyBand] | None,
        shifts: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Invalid bits of one dither on the mosaic grid, and its light ``(3, H, W)`` or None."""
        side = detector_side(shape)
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
            u0, v0 = rotated_grid(shape, side, float(theta_deg))
            for k, band in enumerate(BLANK_BAND_NAMES):
                resample_band(det, BAND_BIT[band], dark if light is None else light[k], u0, v0,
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
        anchors: Sequence[SkyBand] | None = None,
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
        anchors : sequence of SkyBand, optional
            Persistence bands at fixed places.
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
        invalid, lights = [], []
        for core in cores:
            bits, light = self._exposure(
                shape, rng, theta_deg=theta, anchors=anchors, shifts=shifts,
                activity=field_activity * float(np.exp(rng.normal(0.0, self._sigma_exposure))),
            )
            invalid.append(bits if core is None else bits | core)
            if light is not None:
                lights.append(light)

        bits = blank_where_all_invalid(invalid, coverage)
        blank = np.stack([(bits & BAND_BIT[band]) > 0 for band in BAND_NAMES], axis=-1)
        if not self.has_light:
            return blank, None
        valid = [[(coverage > k) & ((bits & BAND_BIT[band]) == 0) for band in BLANK_BAND_NAMES]
                 for k, bits in enumerate(invalid)]
        light = np.zeros(shape + (len(BAND_NAMES),), np.float32)
        # One stack of fresh exposure noise serves the three bands, each
        # pairing it with its exposures in a different order.
        noise = resampled_exposures(shape, DETECTOR_FACTOR, len(lights), rng)
        for b, band in enumerate(BLANK_BAND_NAMES):
            order = np.roll(np.arange(len(lights)), b)
            light[..., BAND_NAMES.index(band)] = median_combined_light(
                np.stack([lights[k][b] for k in order]), np.stack([valid[k][b] for k in order]), noise)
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
