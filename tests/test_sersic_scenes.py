"""Data-free demonstration scenes."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from euclid_polish.image import Role
from euclid_polish.instrument import EUCLID, Band, Instrument
from euclid_polish.photometry import ab_mag_to_electrons
from euclid_polish.sky.generation.sersic_scenes import SersicScenes

REPO = Path(__file__).resolve().parents[1]


def _camera() -> Instrument:
    return Instrument(
        name="MyCam",
        bands=(Band.simple("r", 0.3, psf_fwhm_arcsec=0.7, zeropoint_ab=28.0,
                           exposure_time_s=100.0),),
        lr_scale_arcsec=0.3, hr_scale_arcsec=0.1)


def _expected_fluxes(record, instrument) -> np.ndarray:
    return np.array([ab_mag_to_electrons(record["magnitudes"][b.name], b) for b in instrument.bands])


def test_default_scene_is_a_clean_euclid_image():
    scenes = SersicScenes(size=64)
    scene = scenes.draw(rng=1)

    assert scene.shape == (64, 64, 4) and scene.data.dtype == np.float32
    assert scene.role is Role.CLEAN and scene.is_clean
    assert scene.band_names == EUCLID.band_names
    assert scene.pixel_scale_arcsec == EUCLID.hr_scale_arcsec
    assert np.isfinite(scene.data).all() and scene.data.min() >= 0.0
    assert 5 <= len(scene.metadata["galaxies"]) <= 20
    assert 0 <= len(scene.metadata["stars"]) <= 3


def test_flux_of_each_galaxy_matches_its_magnitudes():
    """Covers the extremes of shape: compact, edge-on, and extended wings."""
    for radius, index, ratio in ((0.1, 0.5, 0.2), (0.1, 4.0, 0.2), (0.3, 4.0, 1.0), (0.3, 1.0, 0.5)):
        scenes = SersicScenes(
            size=512, n_galaxies=1, n_stars=0, half_light_radius_arcsec=(radius, radius),
            sersic_index=(index, index), axis_ratio=(ratio, ratio))
        checked = 0
        for seed in range(12):
            scene = scenes.draw(rng=seed)
            (record,) = scene.metadata["galaxies"]
            margin = 20 * radius / EUCLID.hr_scale_arcsec
            if not all(margin < record[k] < 512 - margin for k in ("x_pix", "y_pix")):
                continue
            np.testing.assert_allclose(
                scene.data.sum(axis=(0, 1), dtype=np.float64),
                _expected_fluxes(record, EUCLID), rtol=0.02)
            checked += 1
        assert checked


def test_galaxy_light_is_centered_on_its_recorded_position():
    scenes = SersicScenes(size=256, n_galaxies=1, n_stars=0, half_light_radius_arcsec=(0.2, 0.2))
    scene = next(s for s in (scenes.draw(rng=i) for i in range(50))
                 if all(80 < s.metadata["galaxies"][0][k] < 176 for k in ("x_pix", "y_pix")))
    (record,) = scene.metadata["galaxies"]
    plane = scene.data[..., 0].astype(np.float64)
    rows, cols = np.indices(plane.shape)
    assert (plane * cols).sum() / plane.sum() == pytest.approx(record["x_pix"], abs=0.05)
    assert (plane * rows).sum() / plane.sum() == pytest.approx(record["y_pix"], abs=0.05)


def test_stars_are_single_pixels_with_their_flux_and_stay_separate():
    scenes = SersicScenes(size=64, n_galaxies=2, n_stars=1)
    galaxies, stars = scenes.draw_with_stars(rng=3)
    (record,) = galaxies.metadata["stars"]

    assert np.count_nonzero(stars[..., 0]) == 1
    np.testing.assert_allclose(
        stars[record["y_pix"], record["x_pix"]], _expected_fluxes(record, EUCLID), rtol=1e-5)
    np.testing.assert_array_equal(scenes.draw(rng=3).data, galaxies.data + stars)


def test_same_seed_gives_the_same_scene():
    scenes = SersicScenes(size=64)
    np.testing.assert_array_equal(scenes.draw(rng=7).data, scenes.draw(rng=7).data)
    assert not np.array_equal(scenes.draw(rng=7).data, scenes.draw(rng=8).data)
    np.testing.assert_array_equal(
        scenes.draw(rng=7).data, scenes.draw(rng=np.random.default_rng(7)).data)


def test_stack_holds_different_scenes():
    scenes = SersicScenes(size=32)
    stack = scenes.stack(3, rng=2)
    assert stack.shape == (3, 32, 32, 4)
    np.testing.assert_array_equal(stack[0], scenes.draw(rng=2).data)
    assert not np.array_equal(stack[0], stack[1])


def test_custom_single_band_instrument():
    camera = _camera()
    scene = SersicScenes(size=48, n_galaxies=0, n_stars=2, instrument=camera).draw(rng=0)
    assert scene.shape == (48, 48, 1)
    assert scene.band_names == ("r",) and scene.pixel_scale_arcsec == 0.1
    expected = sum(_expected_fluxes(star, camera)[0] for star in scene.metadata["stars"])
    assert scene.data.sum() == pytest.approx(expected, rel=1e-5)


def test_density_sets_the_mean_number_of_galaxies():
    # 64 pixels of 0.05 arcsec cover 0.00284 square arcmin, so 2 galaxies on average.
    area = (64 * 0.05 / 60) ** 2
    scenes = SersicScenes(size=64, density_per_arcmin2=2.0 / area, n_stars=0,
                          half_light_radius_arcsec=(0.1, 0.1))
    rng = np.random.default_rng(0)
    counts = [len(scenes.draw(rng=rng).metadata["galaxies"]) for _ in range(100)]
    assert np.mean(counts) == pytest.approx(2.0, abs=0.5)
    assert min(counts) < max(counts)


def test_faint_galaxies_outnumber_bright_ones():
    scenes = SersicScenes(size=32, n_galaxies=200, n_stars=0, half_light_radius_arcsec=(0.05, 0.05))
    mags = [g["magnitudes"]["VIS"] for g in scenes.draw(rng=0).metadata["galaxies"]]
    assert min(mags) >= 20.0 and max(mags) <= 25.0
    assert np.median(mags) == pytest.approx(24.03, abs=0.2)      # of 10**(0.3 m) on 20 to 25


@pytest.mark.parametrize(("settings", "message"), [
    ({"size": 63}, "multiple of 2"),
    ({"n_galaxies": 3, "density_per_arcmin2": 10.0}, "not both"),
    ({"n_galaxies": (5, 2)}, "n_galaxies"),
    ({"n_stars": -1}, "n_stars"),
    ({"axis_ratio": (0.2, 1.5)}, "axis_ratio"),
    ({"half_light_radius_arcsec": (0.0, 1.0)}, "half_light_radius_arcsec"),
    ({"galaxy_mag": (25.0, 20.0)}, "galaxy_mag"),
    ({"density_per_arcmin2": -1.0}, "density_per_arcmin2"),
])
def test_bad_settings_are_named(settings, message):
    with pytest.raises(ValueError, match=message):
        SersicScenes(**settings)


def test_needs_no_files_and_no_tensorflow(tmp_path):
    cwd, data = tmp_path / "cwd", tmp_path / "data"
    cwd.mkdir()
    data.mkdir()
    code = (
        "import sys\n"
        "from euclid_polish.sky.generation.sersic_scenes import SersicScenes\n"
        "assert SersicScenes(size=32).draw(rng=0).data.any()\n"
        "assert 'tensorflow' not in sys.modules\n"
    )
    env = {**os.environ, "EUCLID_POLISH_DATA_DIR": str(data), "PYTHONPATH": str(REPO)}
    subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env, check=True)
    assert not any(cwd.iterdir()) and not any(data.iterdir())
