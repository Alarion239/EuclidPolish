"""A rotation pool says what was done to the wings of its kernels, and another one does not replace it."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.instrument import EUCLID
from euclid_polish.psf import PSF, EnsemblePSF, PSFSet
from euclid_polish.psf.rotpool import (
    build_rotation_pool,
    load_all_band_rotpools,
    load_band_rotpool,
    pool_wings,
    rotpool_path,
)
from scripts import pregenerate_psf_rotations

SCALE = EUCLID.hr_scale_arcsec
VIS = EUCLID["VIS"]


def noisy_sets(noise: float = 2e-5, side: int = 41) -> dict[str, PSFSet]:
    """One kernel per band, with wing noise of both signs."""
    rng = np.random.default_rng(3)
    sets = {}
    for band in EUCLID.bands:
        data = PSF.gaussian(band.psf_fwhm_arcsec, SCALE, side).data + rng.normal(0.0, noise, (side, side))
        sets[band.name] = PSFSet.from_psfs([PSF(data.astype(np.float32), SCALE, oversampling=2)])
    return sets


def build(folder, sets=None, **options):
    return build_rotation_pool(sets or noisy_sets(), psf_dir=str(folder), rotations=2, seed=1, **options)


def test_a_pool_says_how_its_wings_were_made(tmp_path):
    build(tmp_path / "old")
    build(tmp_path / "new", wings="halo_matched")
    assert pool_wings(str(tmp_path / "old")) == "as_measured"
    assert pool_wings(str(tmp_path / "new")) == "halo_matched"


def test_a_pool_without_the_card_is_as_measured(tmp_path):
    build(tmp_path)
    for band in EUCLID.bands:
        with fits.open(rotpool_path(band, str(tmp_path)), mode="update") as hdul:
            del hdul[0].header["WINGS"]
    assert pool_wings(str(tmp_path)) == "as_measured"


def test_bands_with_different_wings_are_refused(tmp_path):
    build(tmp_path, {"VIS": noisy_sets()["VIS"]}, wings="halo_matched")
    rest = {name: kernels for name, kernels in noisy_sets().items() if name != "VIS"}
    build(tmp_path, rest)
    with pytest.raises(ValueError, match="VIS halo_matched, Y_E as_measured"):
        pool_wings(str(tmp_path))


@pytest.mark.parametrize("change", [{"wings": "halo_matched"}, {"signed": True}])
def test_another_pool_is_replaced_only_when_asked(tmp_path, change):
    build(tmp_path)
    before = (tmp_path / "euclid_psf_rotpool_VIS.fits").read_bytes()
    sets = noisy_sets()
    if change.pop("signed", False):
        sets = {name: kernels.as_signed() for name, kernels in sets.items()}
    with pytest.raises(FileExistsError, match="overwrite"):
        build(tmp_path, sets, **change)
    assert (tmp_path / "euclid_psf_rotpool_VIS.fits").read_bytes() == before
    build(tmp_path, sets, overwrite=True, **change)
    assert (tmp_path / "euclid_psf_rotpool_VIS.fits").read_bytes() != before


def test_a_pool_of_the_same_kind_is_replaced(tmp_path):
    build(tmp_path)
    build(tmp_path)


@pytest.fixture
def kernels(tmp_path):
    folder = tmp_path / "kernels"
    for band in EUCLID.bands:
        noisy_sets()[band.name].save(str(folder), band.psf_fits_filename)
    return folder


def script(monkeypatch, *argv) -> int:
    monkeypatch.setattr("sys.argv", ["pregenerate_psf_rotations.py", "--rotations", "2", "--workers", "1", *argv])
    return pregenerate_psf_rotations.main()


def test_the_script_can_keep_negative_pixels_in_another_folder(kernels, tmp_path, monkeypatch):
    out = tmp_path / "kept"
    assert script(monkeypatch, "--psf-dir", str(kernels)) == 0
    assert script(monkeypatch, "--psf-dir", str(kernels), "--out-dir", str(out), "--keep-negative-pixels") == 0
    clipped, kept = (load_all_band_rotpools(psf_dir=str(folder)) for folder in (kernels, out))
    assert clipped is not None and kept is not None
    for name in EUCLID.band_names:
        assert not clipped[name].signed and kept[name].signed
        # The first kernel is the one that is not rolled.
        assert min(psf.data.min() for psf in clipped[name].psfs[1:]) == 0.0
        assert min(psf.data.min() for psf in kept[name].psfs[1:]) < 0.0


def test_the_script_does_not_replace_another_pool(kernels, monkeypatch, capsys):
    assert script(monkeypatch, "--psf-dir", str(kernels)) == 0
    options = ("--psf-dir", str(kernels), "--keep-negative-pixels")
    assert script(monkeypatch, *options) == 2
    assert "--overwrite" in capsys.readouterr().out
    assert not load_band_rotpool(VIS, psf_dir=str(kernels)).signed
    assert script(monkeypatch, *options, "--overwrite") == 0
    assert load_band_rotpool(VIS, psf_dir=str(kernels)).signed


def test_the_fingerprint_of_a_model_tells_signed_kernels_apart():
    sets = noisy_sets()
    signed = {name: kernels.as_signed() for name, kernels in sets.items()}
    assert EnsemblePSF(sets).fingerprint() != EnsemblePSF(signed).fingerprint()
