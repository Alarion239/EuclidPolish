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


def inject_random_stars(
    canvas_4ch: np.ndarray, rng: np.random.Generator, *,
    n_stars: int, stellar_prior: EmpiricalStellarPrior,
) -> list[dict]:
    """Draw ``n_stars`` random point sources and DEPOSIT them onto ``canvas_4ch``.

    The on-the-fly forward calls it to inject a FRESH star realization per
    visit (generation instead records a field's fixed validate/test stars via
    :meth:`SkySimulator._draw_star` and re-deposits them with
    :func:`_deposit_star`) — stars are HR deltas added *before* the
    PSF/rebin, so the forward gives them realistic shape; the target keeps
    them in the default starfull regime and drops them in the starless one.
    Returns the per-star metadata (position + four-band magnitudes), so a
    caller can persist it to the source CSV.
    """
    N = canvas_4ch.shape[0]
    stars: list[dict] = []
    for _ in range(int(n_stars)):
        x_pix = float(rng.uniform(0.0, N - 1))
        y_pix = float(rng.uniform(0.0, N - 1))
        mag = stellar_prior.sample_magnitude(rng)
        sed = sample_stellar_sed(rng, mag, stellar_prior)
        band_mags = sed.magnitudes
        _deposit_star(
            canvas_4ch, x_pix, y_pix, mag, band_magnitudes=band_mags,
        )
        stars.append({
            "type": "star", "x_pix": x_pix, "y_pix": y_pix,
            **{_STAR_MAG_KEYS[name]: value for name, value in band_mags.items()},
        })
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
    stars = []
    for mag in mags:
        x_pix = float(rng.uniform(0.0, n_side - 1))
        y_pix = float(rng.uniform(0.0, n_side - 1))
        band_mags = sample_stellar_sed(rng, float(mag), stellar_prior).magnitudes
        stars.append({
            "type": "star", "x_pix": x_pix, "y_pix": y_pix,
            **{_STAR_MAG_KEYS[name]: value for name, value in band_mags.items()},
        })
    return stars


def inject_bright_stars(
    canvas_4ch: np.ndarray, rng: np.random.Generator, *, prior: OffFieldPrior,
    stellar_prior: EmpiricalStellarPrior, mag_min: float, pixel_scale_arcsec: float,
) -> list[dict]:
    """Draw (:func:`draw_bright_stars`) and DEPOSIT the bright in-field stars."""
    stars = draw_bright_stars(rng, canvas_4ch.shape[0], prior=prior, stellar_prior=stellar_prior,
                              mag_min=mag_min, pixel_scale_arcsec=pixel_scale_arcsec)
    for star in stars:
        _deposit_star(canvas_4ch, star["x_pix"], star["y_pix"], star["mag_vis"],
                      band_magnitudes=star_band_magnitudes_from_record(star))
    return stars
