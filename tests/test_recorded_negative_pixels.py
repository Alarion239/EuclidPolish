"""The records of a run say that its kernels kept their negative pixels, whatever made them do so."""

from __future__ import annotations

import pytest

from euclid_polish.forward.record_sets.request import ModelSetup, RecordRun, SplitRequest
from euclid_polish.instrument import EUCLID
from euclid_polish.psf import PSF, PSFSet
from euclid_polish.sky.generation.sky_simulator import SkySimulatorConfig
from euclid_polish.sky.observation.observation_config import ObservationSimulatorConfig


def recorded(folder, *, signed: bool, wings: str = "as_measured", asked: str = "clip") -> str:
    """``psf_negative_pixels`` of the settings that a run with these kernels records."""
    for band in EUCLID.bands:
        kernels = PSFSet.from_psfs([PSF.gaussian(band.psf_fwhm_arcsec, EUCLID.hr_scale_arcsec, 21)])
        (kernels.as_signed() if signed else kernels).save(str(folder), band.psf_fits_filename)
    models = ModelSetup(scenes=SkySimulatorConfig(), population=None, psf_dir=str(folder), psf_wings=wings,
                        observation=ObservationSimulatorConfig(psf_negative_pixels=asked))
    run = RecordRun(records_dir=str(folder), splits=SplitRequest({"test": 1}), models=models, seed=1,
                    log=lambda text: None)
    return run.models.observation.psf_negative_pixels


@pytest.mark.parametrize(("options", "expected"), [
    ({"signed": False}, "clip"),
    ({"signed": True}, "keep"),
    ({"signed": False, "wings": "halo_matched"}, "keep"),
    ({"signed": False, "asked": "keep"}, "keep"),
])
def test_the_run_records_what_its_kernels_do(tmp_path, options, expected):
    assert recorded(tmp_path, **options) == expected


def test_a_folder_without_kernels_records_what_was_asked(tmp_path):
    models = ModelSetup(scenes=SkySimulatorConfig(), population=None, psf_dir=str(tmp_path),
                        observation=ObservationSimulatorConfig())
    run = RecordRun(records_dir=str(tmp_path), splits=SplitRequest({"test": 1}), models=models, seed=1,
                    log=lambda text: None)
    assert run.models is models
