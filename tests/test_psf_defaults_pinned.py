"""The PSF defaults and the record writers keep their values when the defaults move to their homes.

Each pin compares what a call with the defaults gives with a call that spells the old values out, so it is
exact on every platform: the bytes of the cleaned kernels, the kernels that the loaders read from given
folders, the paths, the extraction settings and the defaults in the signatures.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import os

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.image.collection import ImageSet
from euclid_polish.image.core import Image, Role
from euclid_polish.image.tfio import open_writer, write_images
from euclid_polish.instrument import EUCLID
from euclid_polish.psf import EnsemblePSF, psf_library, rotpool
from euclid_polish.psf import core as psf_core
from euclid_polish.psf.core import PSF
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.sky.observation.bright_star_light import join_annuli
from euclid_polish.sky.observation.far_field import join_radii
from euclid_polish.sky.observation.observation_config import ObservationSimulatorConfig
from euclid_polish_lab.psf.psf_extractor import PSFExtractionConfig
from euclid_polish_lab.psf.star_clusters import cluster_star_indices
from euclid_polish_lab.web.steps.euclid import EuclidPSFExtractStep
from tests._homes import same

#: The old defaults of PSF.background_cleaned.
OLD_CLEANING = {"floor_percentile": 0.0, "taper_inner_frac": 0.82, "taper_outer_frac": 0.98}
HR_SCALE = 0.05


def _sha(array: np.ndarray) -> str:
    return hashlib.sha256(f"{array.dtype.str}{array.shape}".encode() + array.tobytes()).hexdigest()


def _kernel(seed: int, side: int = 41) -> np.ndarray:
    """A noisy, slightly elongated kernel with wings out to the stamp edge."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:side, :side] - side // 2
    data = np.exp(-(x * x / 9.0 + y * y / 16.0)) + 1e-3 * rng.random((side, side))
    return (data / data.sum()).astype(np.float32)


def test_background_cleaned_bytes_with_defaults():
    psf = PSF(data=_kernel(0), pixel_scale=HR_SCALE)
    assert _sha(psf.background_cleaned().data) == _sha(psf.background_cleaned(**OLD_CLEANING).data)


def test_gaussian_kernel_side_follows_the_support_rule():
    assert PSF.gaussian(0.2, HR_SCALE).data.shape == (81, 81)      # ceil(10 x 0.2 / 0.05) = 40
    assert PSF.gaussian(0.01, HR_SCALE).data.shape == (33, 33)     # at least 16 pixels from the center
    assert psf_library.psf_half_pixels_for_band(Config.BAND_VIS) == max(16, int(np.ceil(
        10.0 * Config.BAND_VIS.psf_fwhm_arcsec / HR_SCALE)))


@pytest.fixture
def psf_folder(tmp_path):
    """VIS as a set of three kernels and Y_E as one kernel, both at 0.1 arcsec; no J_E or H_E."""
    vis = PSFSet.from_psfs([PSF(data=_kernel(i), pixel_scale=0.1) for i in range(3)])
    vis.save(str(tmp_path), filename=Config.BAND_VIS.psf_fits_filename)
    PSF(data=_kernel(7), pixel_scale=0.1).save(str(tmp_path), filename=Config.BAND_Y_E.psf_fits_filename)
    return str(tmp_path)


def _cleaned(psf: PSF) -> np.ndarray:
    return psf.background_cleaned(**OLD_CLEANING).resampled_to(HR_SCALE).data


def test_load_band_psf_from_a_given_folder(psf_folder):
    loaded = psf_library.load_band_psf(Config.BAND_Y_E, psf_dir=psf_folder)
    raw = PSF.from_fits(os.path.join(psf_folder, Config.BAND_Y_E.psf_fits_filename))
    assert _sha(loaded.data) == _sha(_cleaned(raw))
    assert loaded.pixel_scale == HR_SCALE


def test_load_all_band_psf_sets_from_a_given_folder(psf_folder):
    sets = psf_library.load_all_band_psf_sets(psf_dir=psf_folder, require_empirical=False)
    assert list(sets) == ["VIS", "Y_E", "J_E", "H_E"]
    raw = PSFSet.from_fits(os.path.join(psf_folder, Config.BAND_VIS.psf_fits_filename))
    assert [_sha(p.data) for p in sets["VIS"].psfs] == [_sha(_cleaned(p)) for p in raw.psfs]
    raw_y = PSFSet.from_fits(os.path.join(psf_folder, Config.BAND_Y_E.psf_fits_filename))
    assert [_sha(p.data) for p in sets["Y_E"].psfs] == [_sha(_cleaned(p)) for p in raw_y.psfs]
    for band in (Config.BAND_J_E, Config.BAND_H_E):
        gaussian = PSF.gaussian(band.psf_fwhm_arcsec, HR_SCALE)
        assert [_sha(p.data) for p in sets[band.name].psfs] == [_sha(gaussian.data)]


def test_psf_inventory_and_kinds_of_a_given_folder(psf_folder):
    assert psf_library.psf_inventory(psf_folder) == {
        "VIS": os.path.join(psf_folder, "euclid_psf_VIS.fits"), "Y_E": os.path.join(psf_folder, "euclid_psf_Y.fits"),
        "J_E": None, "H_E": None}
    assert psf_library.psf_kinds(psf_folder) == {
        "VIS": "empirical", "Y_E": "empirical", "J_E": "gaussian", "H_E": "gaussian"}


def test_paths_in_a_given_folder():
    folder = "/data/euclid_psf"
    assert rotpool.rotpool_path(Config.BAND_J_E, folder) == "/data/euclid_psf/euclid_psf_rotpool_J_E.fits"
    assert psf_library.psf_path_for_band(Config.BAND_H_E, folder) == "/data/euclid_psf/euclid_psf_H.fits"


def test_an_empty_folder_gives_bare_file_names():
    # An explicit "" is a folder, not a missing argument: the path stays relative.
    assert rotpool.rotpool_path(Config.BAND_J_E, "") == "euclid_psf_rotpool_J_E.fits"
    assert psf_library.psf_path_for_band(Config.BAND_H_E, "") == "euclid_psf_H.fits"


def test_untapered_nisp_joins_inside_the_stamps_own_taper():
    sets = {band.name: PSFSet.from_psfs([PSF(data=_kernel(k, side=201), pixel_scale=HR_SCALE)]) for k, band
            in enumerate(EUCLID.bands)}
    config = ObservationSimulatorConfig(bright_star_far_field=True, nisp_psf_taper=False)
    annuli = join_annuli(config, EnsemblePSF(sets), EUCLID)
    half = 0.5 * 201 * HR_SCALE
    edge = 0.82 * half
    assert annuli["VIS"] == join_radii(half, (4.5, 6.5), 0.82)
    for name in ("Y_E", "J_E", "H_E"):
        assert annuli[name] == join_radii(half, (edge - (6.5 - 4.5), edge), 0.82)


def test_psf_save_file_name(tmp_path):
    path = PSF(data=_kernel(1), pixel_scale=HR_SCALE).save(str(tmp_path))
    assert path == os.path.join(str(tmp_path), "euclid_psf.fits")


def test_extraction_settings():
    assert same(dataclasses.asdict(PSFExtractionConfig()), {
        "psf_size": 255, "fwhm": 3.0, "threshold": 50.0, "max_iters": 10, "accuracy": 0.001,
        "progress_bar": True, "oversampling": 2, "output_size": None, "fast_builder": True,
        "saturation_core_size": 7, "smoothing_kernel": None, "local_background": None})


def test_console_psf_step_defaults():
    defaults = {param.name: param.default for param in EuclidPSFExtractStep.task_params}
    assert same(defaults, {"stars_per_psf": 400, "min_stars_per_psf": 200, "num_stars": 0,
                           "recipe": "legacy", "output_dir": None})


def _default(function, name: str):
    return inspect.signature(function).parameters[name].default


SCIENCE_DEFAULTS = [
    (psf_library.psf_half_pixels_for_band, "pixel_scale", HR_SCALE),
    (psf_library.psf_side_pixels_for_band, "pixel_scale", HR_SCALE),
    (psf_library.load_band_psf, "target_pixel_scale", HR_SCALE),
    (psf_library.load_all_band_psfs, "target_pixel_scale", HR_SCALE),
    (psf_library.load_band_psf_set, "target_pixel_scale", HR_SCALE),
    (psf_library.load_all_band_psf_sets, "target_pixel_scale", HR_SCALE),
    (rotpool.load_band_rotpool, "target_pixel_scale", HR_SCALE),
    (rotpool.load_all_band_rotpools, "target_pixel_scale", HR_SCALE),
    (PSF.gaussian, "pixel_scale", HR_SCALE),
    (PSF.background_cleaned, "floor_percentile", 0.0),
    (PSF.background_cleaned, "taper_inner_frac", 0.82),
    (PSF.background_cleaned, "taper_outer_frac", 0.98),
    (PSF.save, "filename", "euclid_psf.fits"),
    (cluster_star_indices, "min_stars", 200),
]


@pytest.mark.parametrize(("function", "name", "value"), SCIENCE_DEFAULTS,
                         ids=[f"{f.__qualname__}.{n}" for f, n, _ in SCIENCE_DEFAULTS])
def test_science_defaults_in_signatures(function, name, value):
    assert same(_default(function, name), value)


def test_hr_pixel_scale_constant():
    assert same(psf_core.DEFAULT_HR_PIXEL_SCALE, HR_SCALE)


def _images(n: int) -> list[Image]:
    rng = np.random.default_rng(0)
    return [Image(data=rng.normal(size=(8, 8, 4)).astype(np.float32), pixel_scale_arcsec=HR_SCALE,
                  band_names=("VIS", "Y_E", "J_E", "H_E"), is_clean=True, role=Role.HR, index=i)
            for i in range(n)]


def test_record_writers_in_a_given_folder(tmp_path):
    folder = str(tmp_path / "records")
    assert write_images(_images(2), "hr_test", records_dir=folder) == os.path.join(folder, "hr_test.tfrecord")
    with open_writer("dirty_test", records_dir=folder) as writer:
        writer.write(_images(1)[0])
    assert writer.path == os.path.join(folder, "dirty_test.tfrecord")
    path = ImageSet.from_images(_images(2)).write(folder, name="clean_test")
    assert path == os.path.join(folder, "clean_test.tfrecord")
    assert sorted(os.listdir(folder)) == ["clean_test.tfrecord", "dirty_test.tfrecord", "hr_test.tfrecord"]
