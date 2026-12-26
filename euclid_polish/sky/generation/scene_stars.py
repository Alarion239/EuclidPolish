"""Stars of a scene: their records, and point sources on the HR grid.

A star has a real position, but one HR pixel is 0.05 arcsec wide. At :data:`NEAREST_PIXEL` the whole star
goes to the closest pixel, up to 0.035 arcsec away. At :data:`EXACT` it becomes a small patch of
weights that sum to one (:func:`subpixel_weights`). The Gaussian of the training target turns the patch into
the same Gaussian centered at the exact position, and the much wider PSF of the observation moves the star
there as well. The patch has small negative weights, which only the plane before any blur shows.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from euclid_polish import _training_defaults as defaults
from euclid_polish.config import Config
from euclid_polish.instrument import EUCLID
from euclid_polish.photometry import MAGNITUDE_COLUMNS, ab_mag_to_electrons
from euclid_polish.sky.generation.stellar_sed import EmpiricalStellarPrior, sample_stellar_sed
from euclid_polish.sky.observation.observation_config import EXACT, NEAREST_PIXEL, STAR_POSITIONS
from euclid_polish.sky.observation.off_field_stars import OffFieldPrior, draw_infield_bright_magnitudes
from euclid_polish.sky.observation.star_points import StarPoints

# The weights fall by a factor of five per pixel; those outside the patch or below the limit would move
# 1e-5 of the light.
_PATCH_RADIUS = 8
_SMALLEST_WEIGHT = 1e-5
# For a star of VIS 12 that is 1500 electrons per pixel of false light around its target, for one of VIS 17
# still 15, where the noise is 5. The precise patch drops only weights with less than a tenth of an electron.
_PRECISE_RADIUS = 16
_SMALLEST_LIGHT_E = 0.1
#: Pixels of the ring on which the weights are solved. It is so long that its ends do not meet.
_RING = 128
_TARGET_SIGMA_PIXELS = (
    defaults.TARGET_PSF_FWHM_ARCSEC / EUCLID.hr_scale_arcsec / (2.0 * math.sqrt(2.0 * math.log(2.0))))


def subpixel_weights(offset: float, radius: int = _PATCH_RADIUS) -> np.ndarray:
    """Weights along one axis that put a point ``offset`` HR pixels from the middle of the patch.

    Convolved with the sampled Gaussian of the training target (FWHM 0.066 arcsec) they give the Gaussian
    centered at ``offset``, sampled on the same pixels. Splitting the point between two pixels instead would
    keep its center but widen it: its target would lose 27% of its sharpness (sum of squares).

    Parameters
    ----------
    offset : float
        Position of the point, -0.5 to 0.5.
    radius : int, optional
        Pixels on each side of the middle one.

    Returns
    -------
    ndarray, shape (2 radius + 1,)
        They sum to 1; the outer ones alternate in sign.
    """
    pixels = np.arange(_RING) - _RING // 2

    def spectrum(center: float) -> np.ndarray:
        samples = np.exp(-0.5 * ((pixels - center) / _TARGET_SIGMA_PIXELS) ** 2)
        return np.fft.rfft(np.fft.ifftshift(samples))

    ring = np.fft.fftshift(np.fft.irfft(spectrum(offset) / spectrum(0.0), _RING))
    weights = ring[_RING // 2 - radius:_RING // 2 + radius + 1]
    return weights / weights.sum()


def star_band_magnitudes_from_record(star: dict) -> dict[str, float]:
    """Read the current persisted four-band stellar magnitudes."""
    return {
        band_name: float(star[MAGNITUDE_COLUMNS[band_name]])
        for band_name in Config.LR_INPUT_BAND_NAMES
    }


def _deposit_star(
    canvas_4ch: np.ndarray,
    x_pix: float,
    y_pix: float,
    mag_vis: float,
    *,
    band_magnitudes: dict[str, float],
    positions: str = NEAREST_PIXEL,
    precise: bool = False,
) -> None:
    """Drop a point source in all four bands. ``positions`` is of STAR_POSITIONS."""
    deposit_point(canvas_4ch, x_pix, y_pix, _band_fluxes(band_magnitudes), positions=positions,
                  precise=precise)


def _band_fluxes(band_magnitudes: dict[str, float]) -> list[float]:
    """Electrons in the four bands."""
    return [float(ab_mag_to_electrons(float(band_magnitudes[name]), Config.get_band(name)))
            for name in Config.LR_INPUT_BAND_NAMES]


def star_points(stars: Sequence[dict]) -> StarPoints:
    """The positions and fluxes of star records, for the light and the trails of bright stars."""
    n_bands = len(Config.LR_INPUT_BAND_NAMES)
    fluxes = np.array([_band_fluxes(star_band_magnitudes_from_record(star)) for star in stars], np.float64)
    return StarPoints(row=np.array([star["y_pix"] for star in stars], np.float64),
                      column=np.array([star["x_pix"] for star in stars], np.float64),
                      flux_e=fluxes.reshape(len(stars), n_bands))


def deposit_point(canvas: np.ndarray, x_pix: float, y_pix: float, fluxes: Sequence[float], *,
                  positions: str, precise: bool = False) -> None:
    """Add a point of light to ``canvas``, shape ``(H, W, C)``; nothing if it is outside.

    Parameters
    ----------
    canvas : ndarray, electrons per HR pixel
    x_pix, y_pix : float
        Position in HR pixels.
    fluxes : sequence of float, electrons
        One per band.
    positions : {"nearest_pixel", "exact"}
        See the module.
    precise : bool, optional
        Of ``"exact"``: use so wide a patch that the target of a very bright star is right too.
    """
    if positions not in STAR_POSITIONS:
        raise ValueError(f"star positions must be one of {', '.join(STAR_POSITIONS)}, got {positions!r}")
    H, W = canvas.shape[:2]
    ix = int(round(x_pix))
    iy = int(round(y_pix))
    if not (0 <= ix < W and 0 <= iy < H):
        return
    patch = np.ones((1, 1))
    if positions == EXACT:
        radius = _PRECISE_RADIUS if precise else _PATCH_RADIUS
        smallest = _SMALLEST_WEIGHT
        if precise:
            smallest = min(smallest, _SMALLEST_LIGHT_E / max(*fluxes, 1.0))
        patch = np.outer(subpixel_weights(y_pix - iy, radius), subpixel_weights(x_pix - ix, radius))
        patch[np.abs(patch) < smallest] = 0.0
        patch /= patch.sum()
    reach = patch.shape[0] // 2
    top, left = iy - reach, ix - reach
    rows, columns = slice(max(0, top), iy + reach + 1), slice(max(0, left), ix + reach + 1)
    inside = canvas[rows, columns]
    patch = patch[rows.start - top:, columns.start - left:][:inside.shape[0], :inside.shape[1]]
    for k, flux in enumerate(fluxes):
        inside[..., k] += (flux * patch).astype(np.float32)


def deposit_star_record(canvas: np.ndarray, star: dict, *, positions: str = NEAREST_PIXEL,
                        precise: bool = False) -> None:
    """Add the star of one record to ``canvas``. ``positions`` and ``precise`` as in :func:`deposit_point`."""
    _deposit_star(canvas, star["x_pix"], star["y_pix"], star["mag_vis"],
                  band_magnitudes=star_band_magnitudes_from_record(star), positions=positions,
                  precise=precise)


def draw_star_record(rng: np.random.Generator, position: tuple[float, float],
                     stellar_prior: EmpiricalStellarPrior, *, mag_vis: float | None = None) -> dict:
    """The record of a star at ``position``. Its VIS magnitude is drawn too unless ``mag_vis`` gives it."""
    if mag_vis is None:
        mag_vis = stellar_prior.sample_magnitude(rng)
    magnitudes = sample_stellar_sed(rng, mag_vis, stellar_prior).magnitudes
    return {
        "type": "star", "x_pix": float(position[0]), "y_pix": float(position[1]),
        **{MAGNITUDE_COLUMNS[name]: value for name, value in magnitudes.items()},
    }


def _random_position(rng: np.random.Generator, side: int) -> tuple[float, float]:
    return float(rng.uniform(0.0, side - 1)), float(rng.uniform(0.0, side - 1))


def inject_random_stars(
    canvas_4ch: np.ndarray, rng: np.random.Generator, *,
    n_stars: int, stellar_prior: EmpiricalStellarPrior, positions: str = NEAREST_PIXEL,
    precise: bool = False,
) -> list[dict]:
    """Draw ``n_stars`` random point sources and DEPOSIT them onto ``canvas_4ch``.

    The on-the-fly forward calls it to inject a FRESH star realization per
    visit (generation instead records a field's fixed validate/test stars, and
    the observation adds them from the records) — stars are points added *before* the
    PSF/rebin, so the forward gives them realistic shape; the target keeps
    them.
    Returns the per-star metadata (position + four-band magnitudes), so a
    caller can persist it to the source CSV.
    """
    side = canvas_4ch.shape[0]
    stars = []
    for _ in range(int(n_stars)):
        star = draw_star_record(rng, _random_position(rng, side), stellar_prior)
        deposit_star_record(canvas_4ch, star, positions=positions, precise=precise)
        stars.append(star)
    return stars


def draw_bright_stars(
    rng: np.random.Generator, n_side: int, *, prior: OffFieldPrior,
    stellar_prior: EmpiricalStellarPrior, mag_min: float, pixel_scale_arcsec: float,
) -> list[dict]:
    """Star records for the in-field stars brighter than ``stellar_prior``'s
    law (``mag_min`` .. its bright end) at the DR1 Wide counts; colors from
    the stellar prior's Euclid color model (its brightest bin)."""
    area_deg2 = (n_side * pixel_scale_arcsec / 3600.0) ** 2
    mags = draw_infield_bright_magnitudes(
        rng, prior, float(mag_min), float(stellar_prior.magnitude_law.mag_bright), area_deg2)
    return [draw_star_record(rng, _random_position(rng, n_side), stellar_prior, mag_vis=float(mag))
            for mag in mags]


def inject_bright_stars(
    canvas_4ch: np.ndarray, rng: np.random.Generator, *, prior: OffFieldPrior,
    stellar_prior: EmpiricalStellarPrior, mag_min: float, pixel_scale_arcsec: float,
    positions: str = NEAREST_PIXEL, precise: bool = False,
) -> list[dict]:
    """Draw (:func:`draw_bright_stars`) and DEPOSIT the bright in-field stars."""
    stars = draw_bright_stars(rng, canvas_4ch.shape[0], prior=prior, stellar_prior=stellar_prior,
                              mag_min=mag_min, pixel_scale_arcsec=pixel_scale_arcsec)
    for star in stars:
        deposit_star_record(canvas_4ch, star, positions=positions, precise=precise)
    return stars
