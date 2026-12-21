"""``reconstruct_cutout_at`` reuses only cutouts of the same request, and removes the record of the model
behind an SR that it replaces."""
from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish_lab.eval import cutout_reconstruction
from tests._production_fixtures import FakeProductionModel

BANDS = Config.LR_INPUT_BAND_NAMES
RA, DEC, SIZE = 150.0, 2.0, 12


def _write_cutout(path, ra, dec, size, *, wcs=True, value=1.0):
    header = fits.Header()
    header["MAGZERO"] = 24.6
    if wcs:
        header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
        header["CRVAL1"], header["CRVAL2"] = ra, dec
        header["CRPIX1"] = header["CRPIX2"] = (size + 1) / 2
        header["CDELT1"], header["CDELT2"] = -0.1 / 3600, 0.1 / 3600
    fits.PrimaryHDU(np.full((size, size), value, np.float32), header=header).writeto(
        path, overwrite=True)


@pytest.fixture
def archive(monkeypatch):
    """A fake archive that records every download."""
    downloads = []

    def fetch(*, ra, dec, band_name, output_file, cutout_size_vis_pixels):
        downloads.append((band_name, ra, dec, cutout_size_vis_pixels))
        _write_cutout(output_file, ra, dec, cutout_size_vis_pixels)
        return True, None

    monkeypatch.setattr(cutout_reconstruction, "fetch_cutout_at", fetch)
    return downloads


def _run(out_dir, ra=RA, dec=DEC, size=SIZE):
    return cutout_reconstruction.reconstruct_cutout_at(FakeProductionModel(), ra, dec, size, str(out_dir), render=False)


def test_the_same_request_is_not_downloaded_twice(tmp_path, archive):
    _run(tmp_path)
    assert json.loads((tmp_path / "VIS.request.json").read_text()) == {
        "ra": RA, "dec": DEC, "cutout_size_vis_pixels": SIZE}
    _run(tmp_path)
    assert [band for band, *_ in archive] == list(BANDS)


@pytest.mark.parametrize("changed", [{"size": SIZE + 1}, {"dec": DEC + 1 / 3600}, {"ra": RA + 1 / 3600}])
def test_another_position_or_size_is_downloaded_again(tmp_path, archive, changed):
    _run(tmp_path)
    archive.clear()
    result = _run(tmp_path, **changed)
    assert len(archive) == len(BANDS)
    size = changed.get("size", SIZE)
    assert result["bands"]["VIS"]["shape"] == (size, size)
    _run(tmp_path, **changed)
    assert len(archive) == len(BANDS)


def test_a_failed_download_leaves_no_sidecar_for_the_old_request(tmp_path, archive, monkeypatch):
    _run(tmp_path)
    monkeypatch.setattr(cutout_reconstruction, "fetch_cutout_at", lambda **_kw: (False, "offline"))
    with pytest.raises(RuntimeError, match="offline"):
        _run(tmp_path, dec=DEC + 1.0)
    assert not (tmp_path / "VIS.request.json").exists()


@pytest.mark.parametrize(("ra", "dec", "size", "wcs", "reused"), [
    (RA, DEC, SIZE, True, True),
    (RA, DEC, SIZE - 1, True, True),                # the service rounds a request down
    (RA, DEC, SIZE + 20, True, False),
    (RA, DEC + 1 / 3600, SIZE, True, False),
    (RA, DEC, SIZE, False, False),                  # nothing says where it points
])
def test_a_cutout_without_a_sidecar_is_judged_by_its_header(tmp_path, archive, ra, dec, size, wcs, reused):
    for band in BANDS:
        _write_cutout(tmp_path / f"{band}.fits", ra, dec, size, wcs=wcs)
    _run(tmp_path)
    assert len(archive) == (0 if reused else len(BANDS))


def test_positions_on_both_sides_of_ra_zero_are_close(tmp_path, archive):
    for band in BANDS:
        _write_cutout(tmp_path / f"{band}.fits", 359.999999, 0.0, SIZE)
    _run(tmp_path, ra=0.000001, dec=0.0)
    assert archive == []


def test_a_new_sr_drops_the_record_of_the_model_behind_the_old_one(tmp_path, archive):
    (tmp_path / "members.json").write_text('{"member_labels": ["1·psnr", "2·psnr"]}')
    _run(tmp_path)
    assert (tmp_path / "SR.fits").exists() and not (tmp_path / "members.json").exists()
