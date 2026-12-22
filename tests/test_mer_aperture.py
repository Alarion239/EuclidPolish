"""The MER aperture that sets the total flux of a simulated galaxy: its PSF and its extent."""

from __future__ import annotations

import math

import numpy as np
import pytest

from euclid_polish.sky.generation.mer_aperture import (
    GAUSSIAN_IN_STAMP,
    STAR_GROWTH,
    STAR_GROWTH_APERTURE,
    MerAperture,
    maximum_aperture_reach_pixels,
)
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig
from euclid_polish.tng import TNGRenderer

SCALE = 0.05
FWHM = 0.75          # arcsec; the aperture has a radius of 15 pixels


def _round_gaussian(sigma: float, side: int) -> np.ndarray:
    """A round Gaussian galaxy of unit flux on a square stamp, integrated over the pixels."""
    edges = np.arange(side + 1) - side / 2.0
    cumulative = np.array([0.5 * (1.0 + math.erf(edge / sigma / math.sqrt(2.0))) for edge in edges])
    profile = np.diff(cumulative)
    return np.outer(profile, profile).astype(np.float32)


def _total_of_aperture_flux_one(stamp: np.ndarray, kind: str) -> float:
    """The total that the renderer gives a stamp whose catalog aperture flux is 1 electron."""
    aperture = MerAperture.of(FWHM, SCALE, kind)
    inside = TNGRenderer(pixel_scale_arcsec=SCALE).apertures.flux(
        stamp, circular_psf=aperture.kernel, psf_fwhm_arcsec=FWHM, psf_identity=aperture.source,
        cut_at_stamp=aperture.cut_at_stamp)
    return float(stamp.sum()) / inside


def _true_total(sigma: float) -> float:
    """The same from the closed form: a Gaussian blurred by a Gaussian is one, and its growth is known."""
    radius = FWHM / SCALE
    inside = 0.0
    for core, share in ((STAR_GROWTH.core_sigma, 1.0 - STAR_GROWTH.wing_share),
                        (STAR_GROWTH.wing_sigma, STAR_GROWTH.wing_share)):
        variance = sigma**2 + (core * radius) ** 2
        inside += share * (1.0 - math.exp(-0.5 * radius**2 / variance))
    return 1.0 / inside


def test_the_star_growth_kernel_has_the_growth_curve_of_real_stars():
    fwhm = 40.0
    kernel = STAR_GROWTH.kernel(fwhm)
    half = kernel.shape[0] // 2
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    flux = {diameter: kernel[np.hypot(x, y) <= diameter * fwhm / 2.0].sum() for diameter in (1, 2, 3, 4)}
    assert kernel.sum() == pytest.approx(1.0, abs=1e-5)
    # The medians of 863 Q1 stars in the MER catalog.
    assert [flux[d] / flux[2] for d in (1, 3, 4)] == pytest.approx([0.522, 1.200, 1.284], abs=0.008)
    # 49 isolated Q1 stars have 1.323 +- 0.005 between the 2-FWHM aperture and a radius of 3 arcsec.
    assert 1.0 / flux[2] == pytest.approx(1.323, rel=0.01)


@pytest.mark.parametrize(("sigma", "side", "old_ratio"), [(0.8, 11, 2.05), (1.5, 21, 0.95), (5.0, 51, 0.83),
                                                          (14.0, 141, 0.89)],
                         ids=["tiny", "small", "typical", "large"])
def test_the_total_flux_is_right_for_every_stamp_size(sigma, side, old_ratio):
    stamp, true = _round_gaussian(sigma, side), _true_total(sigma)
    assert _total_of_aperture_flux_one(stamp, STAR_GROWTH_APERTURE) == pytest.approx(true, rel=0.01)
    # The aperture that ends at the stamp makes tiny galaxies far too bright, the Gaussian all others too faint.
    assert _total_of_aperture_flux_one(stamp, GAUSSIAN_IN_STAMP) / true == pytest.approx(old_ratio, abs=0.01)


def test_dark_sky_around_a_stamp_changes_the_flux_only_of_an_aperture_that_ends_at_it():
    stamp = _round_gaussian(1.0, 13)
    wide = np.pad(stamp, 50)
    new = [_total_of_aperture_flux_one(image, STAR_GROWTH_APERTURE) for image in (stamp, wide)]
    old = [_total_of_aperture_flux_one(image, GAUSSIAN_IN_STAMP) for image in (stamp, wide)]
    assert new[0] == pytest.approx(new[1], rel=1e-5)
    assert old[0] > 1.9 * old[1]


def test_the_default_is_the_gaussian_in_the_stamp():
    assert SkySimulatorConfig().vis_aperture == GAUSSIAN_IN_STAMP
    default, named = MerAperture.of(FWHM, SCALE), MerAperture.of(FWHM, SCALE, GAUSSIAN_IN_STAMP)
    assert default.cut_at_stamp and default.source == "q1_mer_photometric_fwhm_gaussian"
    np.testing.assert_array_equal(default.kernel, named.kernel)


def test_the_reach_of_the_renderer_covers_the_wider_kernel():
    class Prior:
        maximum_aperture_fwhm_arcsec = FWHM

    kernel = MerAperture.of(FWHM, SCALE, STAR_GROWTH_APERTURE).kernel
    assert maximum_aperture_reach_pixels(Prior(), None, SCALE) == 15 + 32   # type: ignore[arg-type]
    assert maximum_aperture_reach_pixels(
        Prior(), None, SCALE, STAR_GROWTH_APERTURE) == 15 + kernel.shape[0] // 2  # type: ignore[arg-type]


def test_an_unknown_aperture_is_refused():
    with pytest.raises(ValueError, match="vis_aperture must be one of"):
        MerAperture.of(FWHM, SCALE, "moffat")
    ok, why = SkySimulatorConfig(vis_aperture="moffat").validate()
    assert not ok and "vis_aperture" in str(why)
