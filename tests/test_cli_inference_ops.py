# tests/test_cli_inference_ops.py
from __future__ import annotations

import os
from unittest.mock import MagicMock

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.image import FitsWCS, Image, Role
from euclid_polish.provenance.records import Stamp
from euclid_polish.provenance.store import ProvStore
from euclid_polish_lab.cli.inference_ops import (
    evaluate_production_sr,
    fetch_and_superresolve,
    production_sr,
    reconstruct_and_render,
)
from tests._production_fixtures import FakeProductionModel

BANDS = ("VIS", "Y_E", "J_E", "H_E")


def _lr_img(h=4, w=4, index=0):
    return Image(
        data=np.zeros((h, w, 4), np.float32), pixel_scale_arcsec=0.10,
        band_names=BANDS, is_clean=False, index=index)


def _hr_img(h=8, w=8, value=0.0, index=0):
    return Image(
        data=np.full((h, w, 4), value, np.float32), pixel_scale_arcsec=0.05,
        band_names=BANDS, is_clean=True, index=index)


def test_production_sr_is_stamped_with_its_input(tmp_path):
    store = ProvStore(str(tmp_path / "prov"))
    lr = _lr_img(index=3)
    lr.stamp = Stamp(id=store.mint())
    sr = production_sr(FakeProductionModel(7.0), lr, store=store)
    assert sr.role is Role.SR and sr.index == 3
    assert sr.shape == (8, 8, 4) and sr.band_names == BANDS
    assert float(sr.data.mean()) == pytest.approx(7.0)
    assert sr.pixel_scale_arcsec == Config.DEFAULT_PIXEL_SCALE
    assert sr.stamp is not None and sr.stamp.parents == (lr.stamp.id,)


def test_production_sr_keeps_the_sky_position_and_blanks_enter_as_zero(tmp_path):
    model = FakeProductionModel()
    lr = _lr_img()
    lr.data[1, 1] = np.nan
    lr.fits_wcs = FitsWCS(crpix1=2.5, crpix2=2.5, crval1=10.0, crval2=5.0, cdelt1=-0.1 / 3600,
                          cdelt2=0.1 / 3600, ctype1="RA---TAN", ctype2="DEC--TAN")
    sr = production_sr(model, lr,
                       store=ProvStore(str(tmp_path / "prov")))
    assert np.isfinite(model.seen[0]).all() and np.isnan(lr.data).any()
    assert sr.fits_wcs.pixel_scale_arcsec() == pytest.approx(0.05)
    np.testing.assert_allclose(sr.wcs.calc_footprint(center=False),
                               lr.wcs.calc_footprint(center=False), atol=1e-9)


def test_a_network_with_other_bands_than_the_image_is_refused(tmp_path):
    vis = Image(data=np.zeros((4, 4, 1), np.float32), pixel_scale_arcsec=0.10,
                band_names=("VIS",), is_clean=False)
    with pytest.raises(ValueError, match=r"returned 4 band\(s\) for an image of 1 \(VIS\)"):
        production_sr(FakeProductionModel(np.zeros((8, 8, 4), np.float32)), vis, store=ProvStore(str(tmp_path / "prov")))


def test_reconstruct_and_render_writes_pngs(tmp_path):
    store = ProvStore(str(tmp_path / "prov"))
    lrs = [_lr_img(), _lr_img()]
    paths = reconstruct_and_render(lrs, FakeProductionModel(7.0), str(tmp_path / "out"), store=store)
    assert len(paths) == 2
    for p in paths:
        assert os.path.exists(p) and os.path.getsize(p) > 0


def test_reconstruct_and_render_with_hr(tmp_path):
    store = ProvStore(str(tmp_path / "prov"))
    paths = reconstruct_and_render(
        [_lr_img()], FakeProductionModel(7.0), str(tmp_path / "out"),
        hr_images=[_hr_img()], store=store)
    assert len(paths) == 1
    assert os.path.exists(paths[0]) and os.path.getsize(paths[0]) > 0


def test_fetch_and_superresolve_writes_fits_and_png(tmp_path):
    store = ProvStore(str(tmp_path / "prov"))
    mock_catalog = MagicMock()
    mock_catalog.fetch.return_value = _lr_img(8, 8)

    fits_path, png_path = fetch_and_superresolve(
        ra=10.0, dec=-5.0, size=8, model=FakeProductionModel(7.0),
        out_dir=str(tmp_path / "out"), store=store, catalog=mock_catalog)
    assert os.path.exists(fits_path) and os.path.getsize(fits_path) > 0
    assert os.path.exists(png_path) and os.path.getsize(png_path) > 0
    assert float(Image.from_fits(fits_path).data.mean()) == pytest.approx(7.0)


def test_evaluate_production_sr_pairs_by_index_and_averages_fields():
    knee = float(Config.STRETCH_SCALE_E)
    peak, peak_str = float(Config.PSNR_PEAK_E), float(Config.PSNR_PEAK_STRETCHED)
    lrs = [_lr_img(index=0), _lr_img(index=1), _lr_img(index=2)]
    hrs = [_hr_img(value=9.0, index=1), _hr_img(value=8.0, index=0)]   # field 2: no target
    ticks = []
    out = evaluate_production_sr(FakeProductionModel(7.0), lrs, hrs,
                                 on_progress=lambda i, n: ticks.append((i, n)))
    assert out["n_scored"] == 2
    assert out["psnr_raw"] == pytest.approx(np.mean(
        [10 * np.log10(peak ** 2 / (v - 7.0) ** 2) for v in (8.0, 9.0)]))
    assert out["psnr_stretched"] == pytest.approx(np.mean(
        [10 * np.log10(peak_str ** 2
                       / (np.arcsinh(v / knee) - np.arcsinh(7.0 / knee)) ** 2)
         for v in (8.0, 9.0)]))
    assert ticks == [(1, 3), (2, 3), (3, 3)]


def test_evaluate_production_sr_without_targets_is_nan():
    out = evaluate_production_sr(FakeProductionModel(7.0), [_lr_img()], [])
    assert out["n_scored"] == 0 and np.isnan(out["psnr_raw"])
