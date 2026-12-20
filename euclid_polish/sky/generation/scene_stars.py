"""Stars of a scene: their records, and point sources on the HR grid."""

from __future__ import annotations

import numpy as np

from euclid_polish.config import Config
from euclid_polish.photometry import ab_mag_to_electrons
from euclid_polish.sky.generation.stellar_sed import EmpiricalStellarPrior, sample_stellar_sed
from euclid_polish.sky.observation.off_field_stars import OffFieldPrior, draw_infield_bright_magnitudes

_STAR_MAG_KEYS = {
    "VIS": "mag_vis",
    "Y_E": "mag_y_e",
    "J_E": "mag_j_e",
    "H_E": "mag_h_e",
}


def star_band_magnitudes_from_record(star: dict) -> dict[str, float]:
    """Read the current persisted four-band stellar magnitudes."""
    return {
        band_name: float(star[_STAR_MAG_KEYS[band_name]])
        for band_name in Config.LR_INPUT_BAND_NAMES
    }


def _deposit_star(
    canvas_4ch: np.ndarray,
    x_pix: float,
    y_pix: float,
    mag_vis: float,
    *,
    band_magnitudes: dict[str, float],
) -> None:
    """Drop a point source at the nearest HR pixel in all four bands."""
    H, W, C = canvas_4ch.shape
    ix = int(round(x_pix))
    iy = int(round(y_pix))
    if not (0 <= ix < W and 0 <= iy < H):
        return
    for k, band_name in enumerate(Config.LR_INPUT_BAND_NAMES):
        band = Config.get_band(band_name)
        mag_k = float(band_magnitudes[band_name])
        canvas_4ch[iy, ix, k] += np.float32(ab_mag_to_electrons(mag_k, band))


def deposit_star_record(canvas: np.ndarray, star: dict) -> None:
    """Add the star of one record to ``canvas``."""
    _deposit_star(canvas, star["x_pix"], star["y_pix"], star["mag_vis"],
                  band_magnitudes=star_band_magnitudes_from_record(star))


def draw_star_record(rng: np.random.Generator, position: tuple[float, float],
                     stellar_prior: EmpiricalStellarPrior, *, mag_vis: float | None = None) -> dict:
    """The record of a star at ``position``. Its VIS magnitude is drawn too unless ``mag_vis`` gives it."""
    if mag_vis is None:
        mag_vis = stellar_prior.sample_magnitude(rng)
    magnitudes = sample_stellar_sed(rng, mag_vis, stellar_prior).magnitudes
    return {
        "type": "star", "x_pix": float(position[0]), "y_pix": float(position[1]),
        **{_STAR_MAG_KEYS[name]: value for name, value in magnitudes.items()},
    }


def _random_position(rng: np.random.Generator, side: int) -> tuple[float, float]:
    return float(rng.uniform(0.0, side - 1)), float(rng.uniform(0.0, side - 1))


def inject_random_stars(
    canvas_4ch: np.ndarray, rng: np.random.Generator, *,
    n_stars: int, stellar_prior: EmpiricalStellarPrior,
) -> list[dict]:
    """Draw ``n_stars`` random point sources and DEPOSIT them onto ``canvas_4ch``.

    The on-the-fly forward calls it to inject a FRESH star realization per
    visit (generation instead records a field's fixed validate/test stars, and
    the observation adds them from the records) — stars are HR deltas added *before* the
    PSF/rebin, so the forward gives them realistic shape; the target keeps
    them in the default starfull regime and drops them in the starless one.
    Returns the per-star metadata (position + four-band magnitudes), so a
    caller can persist it to the source CSV.
    """
    side = canvas_4ch.shape[0]
    stars = []
    for _ in range(int(n_stars)):
        star = draw_star_record(rng, _random_position(rng, side), stellar_prior)
        deposit_star_record(canvas_4ch, star)
        stars.append(star)
    return stars


def draw_bright_stars(
    rng: np.random.Generator, n_side: int, *, prior: OffFieldPrior,
    stellar_prior: EmpiricalStellarPrior, mag_min: float, pixel_scale_arcsec: float,
) -> list[dict]:
    """Star records for the in-field stars brighter than ``stellar_prior``'s
    law (``mag_min`` .. its bright end) at the DR1 Wide counts; colours from
    the stellar prior's Euclid colour model (its brightest bin)."""
    area_deg2 = (n_side * pixel_scale_arcsec / 3600.0) ** 2
    mags = draw_infield_bright_magnitudes(
        rng, prior, float(mag_min), float(stellar_prior.magnitude_law.mag_bright), area_deg2)
    return [draw_star_record(rng, _random_position(rng, n_side), stellar_prior, mag_vis=float(mag))
            for mag in mags]


def inject_bright_stars(
    canvas_4ch: np.ndarray, rng: np.random.Generator, *, prior: OffFieldPrior,
    stellar_prior: EmpiricalStellarPrior, mag_min: float, pixel_scale_arcsec: float,
) -> list[dict]:
    """Draw (:func:`draw_bright_stars`) and DEPOSIT the bright in-field stars."""
    stars = draw_bright_stars(rng, canvas_4ch.shape[0], prior=prior, stellar_prior=stellar_prior,
                              mag_min=mag_min, pixel_scale_arcsec=pixel_scale_arcsec)
    for star in stars:
        deposit_star_record(canvas_4ch, star)
    return stars
