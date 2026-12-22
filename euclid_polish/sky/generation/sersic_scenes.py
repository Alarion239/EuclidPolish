"""Demonstration scenes of analytic galaxies, made without any data file.

:class:`SersicScenes` draws Sersic galaxies and point-like stars on the
high-resolution grid of an instrument. It needs no catalog, network or
TensorFlow, which makes it the starting point for tutorials, tests and first
experiments. The calibrated Euclid population is
:class:`~euclid_polish.sky.generation.sky_simulator.SkySimulator`.
"""

from __future__ import annotations

import math
from dataclasses import KW_ONLY, dataclass
from typing import Any

import numpy as np

from euclid_polish.image import Image, Role
from euclid_polish.instrument import EUCLID, Instrument
from euclid_polish.photometry import ab_mag_to_electrons
from euclid_polish.sky.generation.profiles import compute_sersic_stamp
from euclid_polish.sky.generation.scene_stars import deposit_point
from euclid_polish.sky.observation.observation_config import EXACT, NEAREST_PIXEL, STAR_POSITIONS

_DEFAULT_N_GALAXIES = (5, 20)

#: Profiles up to this Sersic index have no sharp cusp, and 5 samples per pixel
#: side render them to 0.3% of the flux. The automatic choice in ``profiles``
#: takes a single sample for disks, too few for a compact or edge-on one.
_SMOOTH_MAX_INDEX = 2.0
_SMOOTH_OVERSAMPLING = 5

#: Offset, in pixels, added to a source center so that its stamp is never cut by
#: the canvas of ``compute_sersic_stamp``. Nothing of this size is allocated.
_FAR_FROM_EDGE = 1_000_000


@dataclass(frozen=True)
class SersicScenes:
    """Random clean scenes of Sersic galaxies and stars.

    The population is illustrative, **not calibrated**: every distribution below
    is a simple shape with a visible parameter, chosen to look plausible. Do not
    use it to measure how well a model works on real sky.

    Magnitudes are AB and refer to the first band of the instrument. In every
    other band a source has the same magnitude on average (a flat spectrum in
    AB), with a random offset per source and band.

    Parameters
    ----------
    size : int, high-resolution pixels
        Side of the square scene. Must be a multiple of ``instrument.rebin``.
    n_galaxies : int or (int, int), optional
        Number of galaxies, or an inclusive range to draw it from. The default
        is 5 to 20. Cannot be combined with ``density_per_arcmin2``.
    density_per_arcmin2 : float, optional
        Mean surface density of galaxies per square arcminute. The number in a
        scene is then Poisson distributed.
    n_stars : int or (int, int)
        Number of stars, or an inclusive range to draw it from.
    instrument : Instrument
        Bands and pixel scales. The default is Euclid.
    galaxy_mag : (float, float), AB mag
        Brightest and faintest galaxy.
    count_slope : float, dex per mag
        Galaxy counts grow as ``10**(count_slope * mag)``. 0 means uniform.
    half_light_radius_arcsec : (float, float), arcsec
        Range of the major-axis half-light radius, drawn uniformly in its
        logarithm.
    sersic_index : (float, float)
        Range of the Sersic index, drawn uniformly. 1 is an exponential disk and
        4 is an elliptical galaxy.
    axis_ratio : (float, float)
        Range of the minor-to-major axis ratio, drawn uniformly.
    star_mag : (float, float), AB mag
        Brightest and faintest star, drawn uniformly.
    color_scatter_mag : float, mag
        Standard deviation of the magnitude offset of a source between the first
        band and each other band.
    star_positions : {"nearest_pixel", "exact"}
        ``"nearest_pixel"`` puts every star on the center of a pixel. ``"exact"`` puts it anywhere, as a
        small patch of weights with negative ones among them
        (:mod:`~euclid_polish.sky.generation.scene_stars`); it needs the pixels of Euclid. Observe such
        scenes with a forward model that has the same setting.

    Notes
    -----
    The light of a galaxy that falls outside the rendered profile (several
    half-light radii) is folded back in, so the flux on an infinite grid equals
    the drawn magnitude. A galaxy near an edge loses the part outside the frame,
    and no galaxy outside the frame sends light into it.

    Examples
    --------
    >>> scenes = SersicScenes(size=64, n_galaxies=3, n_stars=1)
    >>> scene = scenes.draw(rng=0)
    >>> scene.shape
    (64, 64, 4)
    >>> len(scene.metadata["galaxies"])
    3
    """

    size: int = 256
    _: KW_ONLY
    n_galaxies: int | tuple[int, int] | None = None
    density_per_arcmin2: float | None = None
    n_stars: int | tuple[int, int] = (0, 3)
    instrument: Instrument = EUCLID
    galaxy_mag: tuple[float, float] = (20.0, 25.0)
    count_slope: float = 0.3
    half_light_radius_arcsec: tuple[float, float] = (0.1, 0.8)
    sersic_index: tuple[float, float] = (0.5, 4.0)
    axis_ratio: tuple[float, float] = (0.2, 1.0)
    star_mag: tuple[float, float] = (18.0, 24.0)
    color_scatter_mag: float = 0.3
    star_positions: str = NEAREST_PIXEL

    def __post_init__(self) -> None:
        if self.size < 1 or self.size % self.instrument.rebin:
            raise ValueError(
                f"size must be a positive multiple of {self.instrument.rebin} "
                f"(the rebinning of {self.instrument.name}), got {self.size}")
        if self.n_galaxies is not None and self.density_per_arcmin2 is not None:
            raise ValueError("give either n_galaxies or density_per_arcmin2, not both")
        if self.density_per_arcmin2 is not None and not (
                math.isfinite(self.density_per_arcmin2) and self.density_per_arcmin2 >= 0.0):
            raise ValueError(
                f"density_per_arcmin2 must be finite and at least 0, got {self.density_per_arcmin2}")
        if self.n_galaxies is not None:
            _count_range("n_galaxies", self.n_galaxies)
        _count_range("n_stars", self.n_stars)
        _check_range("galaxy_mag", self.galaxy_mag)
        _check_range("star_mag", self.star_mag)
        _check_range("half_light_radius_arcsec", self.half_light_radius_arcsec, above=0.0)
        _check_range("sersic_index", self.sersic_index, above=0.0)
        _check_range("axis_ratio", self.axis_ratio, above=0.0, at_most=1.0)
        if self.star_positions not in STAR_POSITIONS:
            raise ValueError(
                f"star_positions must be one of {', '.join(STAR_POSITIONS)}, got {self.star_positions!r}")
        if self.star_positions == EXACT and self.instrument.hr_scale_arcsec != EUCLID.hr_scale_arcsec:
            raise ValueError(f"star_positions='exact' needs pixels of {EUCLID.hr_scale_arcsec} arcsec, "
                             f"got {self.instrument.hr_scale_arcsec}")
        if not math.isfinite(self.count_slope):
            raise ValueError(f"count_slope must be finite, got {self.count_slope}")
        if not (math.isfinite(self.color_scatter_mag) and self.color_scatter_mag >= 0.0):
            raise ValueError(
                f"color_scatter_mag must be finite and at least 0, got {self.color_scatter_mag}")

    def draw(self, *, rng: int | np.random.Generator | None = None) -> Image:
        """Draw one scene with its galaxies and stars.

        Parameters
        ----------
        rng : int, numpy.random.Generator or None
            Seed or generator. The same seed gives the same scene; ``None``
            gives a new one each time.

        Returns
        -------
        Image, shape (size, size, C), electrons over the exposure stack
            Clean scene on the high-resolution grid, with no PSF, sky or noise.
            ``metadata["galaxies"]`` and ``metadata["stars"]`` list the position,
            magnitudes and shape of every source.
        """
        scene, stars = self.draw_with_stars(rng=rng)
        scene.data += stars
        return scene

    def draw_with_stars(
        self, *, rng: int | np.random.Generator | None = None,
    ) -> tuple[Image, np.ndarray]:
        """Draw one scene with the stars kept apart from the galaxies.

        A forward model can then treat the two differently, for example leave the
        stars out of the truth. Their sum equals :meth:`draw` for the same seed.

        Parameters
        ----------
        rng : int, numpy.random.Generator or None
            Seed or generator.

        Returns
        -------
        galaxies : Image, shape (size, size, C), electrons over the exposure stack
            The galaxies alone. Its metadata lists the stars too.
        stars : ndarray, shape (size, size, C), electrons over the exposure stack
            Each star fills one high-resolution pixel, or a patch with ``star_positions="exact"``, which
            the metadata of ``galaxies`` then says too.
        """
        rng = np.random.default_rng(rng)
        shape = (self.size, self.size, len(self.instrument.bands))
        galaxies = np.zeros(shape, dtype=np.float32)
        stars = np.zeros(shape, dtype=np.float32)
        galaxy_records = [self._add_galaxy(galaxies, rng) for _ in range(self._draw_n_galaxies(rng))]
        star_records = [self._add_star(stars, rng) for _ in range(_draw_count(self.n_stars, rng))]
        said = {} if self.star_positions == NEAREST_PIXEL else {"star_positions": self.star_positions}
        image = Image(
            data=galaxies,
            pixel_scale_arcsec=self.instrument.hr_scale_arcsec,
            band_names=self.instrument.band_names,
            is_clean=True,
            role=Role.CLEAN,
            metadata={"population": "illustrative Sersic scenes",
                      "galaxies": galaxy_records, "stars": star_records, **said},
        )
        return image, stars

    def stack(self, n: int, *, rng: int | np.random.Generator | None = None) -> np.ndarray:
        """Draw ``n`` scenes into one array.

        Parameters
        ----------
        n : int
            Number of scenes.
        rng : int, numpy.random.Generator or None
            Seed or generator shared by all scenes. The first scene equals
            ``draw(rng=rng)`` for an integer seed.

        Returns
        -------
        ndarray, shape (n, size, size, C), electrons over the exposure stack
        """
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        rng = np.random.default_rng(rng)
        return np.stack([self.draw(rng=rng).data for _ in range(n)])

    def _draw_n_galaxies(self, rng: np.random.Generator) -> int:
        if self.density_per_arcmin2 is None:
            return _draw_count(_DEFAULT_N_GALAXIES if self.n_galaxies is None else self.n_galaxies, rng)
        side_arcmin = self.size * self.instrument.hr_scale_arcsec / 60.0
        return int(rng.poisson(self.density_per_arcmin2 * side_arcmin**2))

    def _draw_galaxy_mag(self, rng: np.random.Generator) -> float:
        """Inverse-CDF draw from counts that grow as ``10**(count_slope * mag)``."""
        bright, faint = self.galaxy_mag
        if self.count_slope == 0.0:
            return float(rng.uniform(bright, faint))
        # Measured from the bright end so that the powers stay of order one.
        growth = 10.0 ** (self.count_slope * (faint - bright)) - 1.0
        return bright + math.log10(1.0 + rng.random() * growth) / self.count_slope

    def _draw_band_magnitudes(self, mag: float, rng: np.random.Generator) -> dict[str, float]:
        first, *others = self.instrument.band_names
        offsets = rng.normal(0.0, self.color_scatter_mag, size=len(others))
        return {first: mag} | {
            name: mag + float(offset) for name, offset in zip(others, offsets, strict=True)}

    def _fluxes(self, magnitudes: dict[str, float]) -> np.ndarray:
        return np.array([ab_mag_to_electrons(magnitudes[band.name], band)
                         for band in self.instrument.bands], dtype=np.float32)

    def _add_galaxy(self, canvas: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
        magnitudes = self._draw_band_magnitudes(self._draw_galaxy_mag(rng), rng)
        x, y = (float(v) for v in rng.uniform(-0.5, self.size - 0.5, size=2))
        log_radius = rng.uniform(*np.log(self.half_light_radius_arcsec))
        radius = float(np.exp(log_radius))
        index = float(rng.uniform(*self.sersic_index))
        axis_ratio = float(rng.uniform(*self.axis_ratio))
        angle = float(rng.uniform(0.0, math.pi))

        far = 2 * _FAR_FROM_EDGE
        stamp, (top, _, left, _) = compute_sersic_stamp(
            (far, far), n=index, r_e=radius, q=axis_ratio, theta_rad=angle,
            x0=x + _FAR_FROM_EDGE, y0=y + _FAR_FROM_EDGE,
            pixel_scale=self.instrument.hr_scale_arcsec,
            csub=_SMOOTH_OVERSAMPLING if index <= _SMOOTH_MAX_INDEX else None,
        )
        _add_clipped(canvas, stamp / stamp.sum(dtype=np.float64),
                     top - _FAR_FROM_EDGE, left - _FAR_FROM_EDGE, self._fluxes(magnitudes))
        return {"x_pix": x, "y_pix": y, "magnitudes": magnitudes,
                "half_light_radius_arcsec": radius, "sersic_index": index,
                "axis_ratio": axis_ratio, "angle_rad": angle}

    def _add_star(self, canvas: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
        magnitudes = self._draw_band_magnitudes(float(rng.uniform(*self.star_mag)), rng)
        if self.star_positions == EXACT:
            x, y = (float(v) for v in rng.uniform(-0.5, self.size - 0.5, size=2))
            deposit_point(canvas, x, y, self._fluxes(magnitudes).tolist(), positions=EXACT)
            return {"x_pix": x, "y_pix": y, "magnitudes": magnitudes}
        x, y = (int(v) for v in rng.integers(0, self.size, size=2))
        canvas[y, x] += self._fluxes(magnitudes)
        return {"x_pix": x, "y_pix": y, "magnitudes": magnitudes}


def _add_clipped(canvas: np.ndarray, stamp: np.ndarray, top: int, left: int,
                 fluxes: np.ndarray) -> None:
    """Add ``stamp * fluxes`` with its corner at (top, left), cut at the canvas."""
    height, width = canvas.shape[:2]
    y0, y1 = max(top, 0), min(top + stamp.shape[0], height)
    x0, x1 = max(left, 0), min(left + stamp.shape[1], width)
    part = stamp[y0 - top:y1 - top, x0 - left:x1 - left]
    canvas[y0:y1, x0:x1] += (part[..., None] * fluxes).astype(np.float32)


def _count_range(name: str, value: int | tuple[int, int]) -> tuple[int, int]:
    """``value`` as an inclusive ``(low, high)`` range of counts."""
    low, high = value if isinstance(value, (tuple, list)) else (value, value)
    if int(low) != low or int(high) != high or not 0 <= low <= high:
        raise ValueError(
            f"{name} must be a count of at least 0 or an increasing (low, high) pair, got {value}")
    return int(low), int(high)


def _draw_count(value: int | tuple[int, int], rng: np.random.Generator) -> int:
    low, high = _count_range("count", value)
    return int(rng.integers(low, high + 1))


def _check_range(name: str, value: tuple[float, float], *,
                 above: float = -math.inf, at_most: float = math.inf) -> None:
    low, high = value
    if not (math.isfinite(low) and math.isfinite(high) and above < low <= high <= at_most):
        limits = "" if above == -math.inf else f" above {above:g}"
        limits += "" if at_most == math.inf else f" and at most {at_most:g}"
        raise ValueError(
            f"{name} must be an increasing pair of finite numbers{limits}, got {value}")
