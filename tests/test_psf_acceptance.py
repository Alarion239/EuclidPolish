"""The acceptance test of a kernel set: width, ripple and wings against real stars."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.instrument import EUCLID
from euclid_polish.psf import PSF, PSFSet
from euclid_polish.psf.wings import radius_map
from euclid_polish.sky.observation.far_field import load_far_field_params
from euclid_polish.sky.observation.psf_wings import expected_light_beyond
from euclid_polish_lab.psf.acceptance import (
    check_kernels,
    format_reports,
    kernel_fwhm,
    kernel_ripple,
    moffat_fwhm,
)

SIDE = 1023
FWHM = 0.42
HALF = SIDE / 2 * 0.05


def _moffat(r: np.ndarray, fwhm: float) -> np.ndarray:
    return (1 + (r / (fwhm / 2 / np.sqrt(2 ** (1 / 3) - 1))) ** 2) ** -3.0


def _stamps(n: int = 20) -> list[np.ndarray]:
    y, x = np.indices((25, 25)) - 12
    rng = np.random.default_rng(1)
    return [1e4 * _moffat(np.hypot(y - dy, x - dx) * 0.1, FWHM) + 3.0 for dy, dx in rng.uniform(-0.5, 0.5, (n,
    2))]


def _kernels(fwhm: float = FWHM, ripple: float = 0.0, level: float = 0.0, wings: float = 1.0) -> PSFSet:
    r = radius_map((SIDE, SIDE), 0.05)
    law = load_far_field_params().bands["H_E"]
    halo = 1.35 * wings * law.halo_at(np.maximum(r, 3.0)) / 4 * (r >= 3.0)     # 1.35: the spikes, spread over the ring
    core = _moffat(r, fwhm)
    data = core / core.sum() + halo + level
    y, x = np.indices(data.shape)
    data += ripple * data.max() * (-1.0) ** (y + x) * (r < 0.5)
    return PSFSet.from_psfs([PSF(data=(data / data.sum()).astype(np.float32), pixel_scale=0.05).background_cleaned()])


def _report(**defects):
    expected = {radius: expected_light_beyond("H_E", radius, HALF) for radius in (5.5, 10.0)}
    return check_kernels(_kernels(**defects), "H_E", _stamps(), expected)


def test_the_width_of_a_known_star():
    assert np.median([moffat_fwhm(stamp, "H_E") for stamp in _stamps()]) == pytest.approx(FWHM, rel=2e-3)
    assert kernel_fwhm(_kernels().psfs[0], "H_E") == pytest.approx(FWHM, rel=5e-3)


def test_the_ripple_of_a_known_checkerboard():
    assert kernel_ripple(_kernels().psfs[0]) < 0.005
    assert kernel_ripple(_kernels(ripple=0.1).psfs[0]) == pytest.approx(0.1, abs=0.012)


def test_a_good_set_passes():
    report = _report()
    assert report.failures == []
    assert "pass" in format_reports([report])


@pytest.mark.parametrize("defects, reason", [
    ({"fwhm": 0.93 * FWHM}, "width is 0.9"), ({"ripple": 0.1}, "ripple is"),
    ({"level": 6e-8}, "light beyond 5.5 arcsec"), ({"wings": 0.5}, "light beyond 10 arcsec")])
def test_each_defect_fails_with_its_reason(defects, reason):
    report = _report(**defects)
    assert any(reason in failure for failure in report.failures)
    assert reason in format_reports([report]) and "FAIL" in format_reports([report])


def test_too_few_stars_are_an_error():
    with pytest.raises(ValueError, match="the width needs 10"):
        check_kernels(_kernels(), "H_E", _stamps(5), {5.5: 0.03})


def test_the_script_prints_a_table_and_fails_for_a_bad_set(tmp_path, capsys):
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_psf_kernels.py"
    spec = importlib.util.spec_from_file_location("check_psf_kernels", path)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    stars = tmp_path / "stars" / "H_E"
    stars.mkdir(parents=True)
    for i, stamp in enumerate(_stamps()):
        fits.writeto(stars / f"star_{i:04d}_25.fits", stamp)
    fits.writeto(stars / "star_0099_25.fits", np.zeros((25, 25)))      # saturated: left out
    band = EUCLID.bands[3]
    arguments = ["--psf-dir", str(tmp_path), "--stars", str(tmp_path / "stars"), "--bands", "H_E"]
    _kernels().save(str(tmp_path), filename=band.psf_fits_filename)
    assert script.main(arguments) == 0
    assert "pass" in capsys.readouterr().out
    _kernels(level=6e-8).save(str(tmp_path), filename=band.psf_fits_filename)
    assert script.main(arguments) == 1
    assert "H_E: light beyond 5.5 arcsec is" in capsys.readouterr().out
    assert script.main([*arguments, "--wings", "halo_matched"]) == 0
