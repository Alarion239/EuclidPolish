"""The corrected extraction: smoothing between iterations, a local sky and masked neighbors."""

from __future__ import annotations

import numpy as np
import pytest

from euclid_polish.psf.wings import radius_map
from euclid_polish_lab.psf.acceptance import kernel_ripple, light_beyond
from euclid_polish_lab.psf.local_background import LocalBackground, NoLocalBackground
from euclid_polish_lab.psf.psf_extractor import (
    PSFExtractionConfig,
    PSFExtractor,
    Rejection,
    StarRejected,
)
from euclid_polish_lab.sky.observation.psf_extraction import EXTRACTION_RECIPES, star_background
from euclid_polish_lab.web.steps.registry import REGISTRY
from euclid_polish_lab.web.steps.task_params import TaskParamError

SIDE = 511
SKY = 2.0
FLUX = 1.0e6


class PowerLawWings:
    """A halo falling as r^-3 without spikes; 1.6e-5 of the flux per 0.1 arcsec pixel at 3 arcsec."""

    def halo_at(self, r):
        return 4.32e-4 * np.asarray(r, dtype=float) ** -3

    def ridge_at(self, r):
        return np.zeros_like(np.asarray(r, dtype=float))


#: Light of the law beyond 3 arcsec: the integral of 2 pi r halo, 100 pixels per square arcsec.
BEYOND_APERTURE = 2 * np.pi * 4.32e-4 * 100 / 3.0


def _star(seed: int = 0, *, sky: float = SKY, noise: float = 0.0, shift=(0.0, 0.0)) -> np.ndarray:
    """A star of flux ``FLUX`` with the wings of :class:`PowerLawWings` on a flat sky."""
    y, x = np.indices((SIDE, SIDE)) - SIDE // 2
    r = np.hypot(y - shift[0], x - shift[1]) * 0.1
    wings = PowerLawWings().halo_at(np.maximum(r, 3.0)) * (r >= 3.0)
    core = np.exp(-0.5 * (r / 0.18) ** 2) * (r < 3.0)
    image = core * (1.0 - BEYOND_APERTURE) / core.sum() + wings
    return image * FLUX + sky + np.random.default_rng(seed).normal(0.0, noise, image.shape)


def _background(**changes) -> LocalBackground:
    return LocalBackground(**{"law": PowerLawWings(), "law_pixel_arcsec": 0.1,
                              "light_beyond_aperture": BEYOND_APERTURE} | changes)


def test_the_sky_leaves_the_wings_of_the_star_whole():
    star = _background().measure(_star())
    assert star.sky == pytest.approx(SKY, abs=1e-3)
    assert star.flux == pytest.approx(FLUX, rel=2e-3)
    # The plain annulus median takes the wings for sky; over the stamp that is 1.1% of the light of the star.
    radius = radius_map((SIDE, SIDE), 0.1)
    plain = np.median(_star()[(radius >= 16) & (radius < 24)])
    assert (plain - SKY) * SIDE ** 2 / FLUX == pytest.approx(0.0142, abs=0.001)


def test_neighbors_are_masked_and_the_star_is_not():
    image = _star(noise=0.5)
    y, x = np.indices(image.shape)
    neighbor = 5000.0 * np.exp(-0.5 * ((y - 330) ** 2 + (x - 300) ** 2) / 3.0 ** 2)
    alone, crowded = _background().measure(image), _background().measure(image + neighbor)
    assert not crowded.free[neighbor > 5.0].any()
    assert crowded.free[radius_map(image.shape, 0.1) < 3.0].all()
    assert alone.free.mean() > 0.9
    assert crowded.sky == pytest.approx(alone.sky, abs=0.01)
    assert crowded.flux == pytest.approx(alone.flux, rel=2e-3)


def test_pixels_without_data_count_neither_as_sky_nor_as_star():
    image = _star()
    image[:120] = 0.0
    image[:, 480:] = np.nan
    star = _background().measure(image)
    assert not star.free[:120].any() and not star.free[:, 480:].any()
    assert star.sky == pytest.approx(SKY, abs=1e-3)


def test_a_star_without_enough_sky_is_rejected():
    image = _star()
    image[radius_map(image.shape, 0.1) > 17.0] = 0.0
    with pytest.raises(NoLocalBackground, match="of the annulus is free"):
        _background().measure(image)
    extractor = PSFExtractor(PSFExtractionConfig(psf_size=51, local_background=_background(), progress_bar=False))
    with pytest.raises(StarRejected) as rejected:
        extractor.extract_psf_star_from_cutout(image)
    assert rejected.value.reason is Rejection.NO_BACKGROUND


@pytest.mark.parametrize("changes", [{"annulus_arcsec": (2.0, 24.0)}, {"annulus_arcsec": (24.0, 16.0)},
                                     {"neighbor_sigma": 0.0}, {"min_free_fraction": 0.0},
                                     {"light_beyond_aperture": 1.0}, {"law_pixel_arcsec": 0.0}])
def test_impossible_settings_are_refused(changes):
    with pytest.raises(ValueError, match="must"):
        _background(**changes)


def _kernel(noise: float, shifts, **settings):
    config = PSFExtractionConfig(psf_size=101, max_iters=10, progress_bar=False, **settings)
    extractor = PSFExtractor(config)
    stars = [extractor.extract_psf_star_from_cutout(_star(i, noise=noise, shift=shift))
             for i, shift in enumerate(shifts)]
    epsf, _ = extractor.build_epsf_from_stars(stars)
    return extractor.cluster_psf(epsf, 0.05)


def test_the_kernel_loses_its_pedestal_and_keeps_its_wings():
    """Light beyond 3.5 arcsec on a stamp of 5 arcsec half side: the pedestal is gone and the wings are those of the star."""
    shifts = np.random.default_rng(3).uniform(-0.5, 0.5, (10, 2))
    truth = _star(sky=0.0)[205:306, 205:306]
    beyond = truth[radius_map(truth.shape, 0.1) > 3.5].sum() / truth.sum()
    before = _kernel(0.0, shifts)
    after = _kernel(0.0, shifts, local_background=_background())
    assert light_beyond(before, 3.5) - beyond > 0.01
    assert light_beyond(after, 3.5) == pytest.approx(beyond, rel=0.03)
    assert after.signed and not before.signed


def test_the_kernel_gets_the_halo_of_the_law_in_the_sky_annulus():
    """The sigma clipping of the builder takes 2e-9 to 4e-9 of the flux per pixel, 0.2 to 0.4% of the light."""
    truth = np.maximum(PowerLawWings().halo_at(np.maximum(radius_map((1023, 1023), 0.05), 3.0)) / 4, 0.0)
    truth[500:523, 500:523] += (1.0 - truth.sum()) / 23 ** 2
    fixed = _background().with_annulus_level(truth - 3e-9, 0.05)
    np.testing.assert_allclose(fixed / fixed.sum(), truth, atol=2e-11)
    assert _background(anchor_kernel=False).with_annulus_level(truth, 0.05) is truth
    small = truth[400:623, 400:623]
    assert _background().with_annulus_level(small, 0.05) is small, "the stamp ends inside the annulus"


def test_smoothing_removes_the_checkerboard_of_noisy_stars():
    shifts = np.random.default_rng(3).uniform(-0.5, 0.5, (12, 2))
    noise = 0.02 * _star(sky=0.0).max()
    rough = _kernel(noise, shifts)
    smooth = _kernel(noise, shifts, smoothing_kernel="quadratic")
    assert kernel_ripple(smooth) < 0.25 * kernel_ripple(rough)


def test_the_default_settings_divide_the_stamp_by_its_sum():
    image = _star(noise=0.5)
    star = PSFExtractor(PSFExtractionConfig(psf_size=101)).extract_psf_star_from_cutout(image)
    stamp = image[205:306, 205:306]
    np.testing.assert_array_equal(star.data, stamp / stamp.sum())
    assert not star.mask.any()


def test_an_unknown_smoothing_kernel_is_refused():
    with pytest.raises(ValueError, match="smoothing_kernel"):
        PSFExtractor(PSFExtractionConfig(smoothing_kernel="cubic"))


def test_the_recipes():
    assert list(EXTRACTION_RECIPES) == ["legacy", "corrected"]
    default = PSFExtractionConfig()
    for band in ("VIS", "Y_E", "J_E", "H_E"):
        assert PSFExtractionConfig(**EXTRACTION_RECIPES["legacy"].settings(band)) == default
    corrected = {band: EXTRACTION_RECIPES["corrected"].settings(band) for band in ("VIS", "Y_E", "J_E", "H_E")}
    assert [corrected[band]["smoothing_kernel"] for band in corrected] == [None] + ["quadratic"] * 3
    beyond = [settings["local_background"].light_beyond_aperture for settings in corrected.values()]
    np.testing.assert_allclose(beyond, [0.0318, 0.0477, 0.0534, 0.0583], atol=2e-4)
    with pytest.raises(ValueError, match="no halo law"):
        star_background("K")


def test_the_console_steps_pass_the_corrections_only_when_chosen():
    extract, pools = REGISTRY.get("extract_euclid_psf"), REGISTRY.get("psf_rotation_pool")
    assert "--recipe" not in extract.build_command({"recipe": "legacy"})
    assert extract.build_command({"recipe": "corrected"})[-2:] == ["--recipe", "corrected"]
    assert "--wings" not in pools.build_command({"wings": "as_measured"})
    assert pools.build_command({"wings": "halo_matched"})[-2:] == ["--wings", "halo_matched"]
    assert pools.build_command({"keep_negative_pixels": "1"})[-1] == "--keep-negative-pixels"
    assert "--keep-negative-pixels" not in pools.build_command({"keep_negative_pixels": "0"})


@pytest.mark.parametrize(("step_id", "correction", "option"), [
    ("extract_euclid_psf", {"recipe": "corrected"}, "--psf-dir"),
    ("psf_rotation_pool", {"wings": "halo_matched"}, "--out-dir"),
    ("psf_rotation_pool", {"keep_negative_pixels": "1"}, "--out-dir"),
])
def test_a_console_step_puts_corrected_files_into_a_folder_of_their_own(step_id, correction, option):
    step = REGISTRY.get(step_id)
    with pytest.raises(TaskParamError, match="output_dir"):
        step.fill_task_params(correction)
    filled = step.fill_task_params({**correction, "output_dir": "data/euclid_psf_new"})
    command = step.build_command(filled)
    assert command[command.index(option) + 1] == "data/euclid_psf_new"
    assert option not in step.build_command(step.fill_task_params({}))


def test_the_pool_step_can_read_the_kernels_of_another_folder():
    command = REGISTRY.get("psf_rotation_pool").build_command({"psf_dir": "data/euclid_psf_new"})
    assert command[command.index("--psf-dir") + 1] == "data/euclid_psf_new"
