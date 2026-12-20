"""The per-object real-cutout reconstruction converts archive ADU/s to
electrons with the header's own MAGZERO, and refuses a cutout without one
(a fallback to the band's simulator zeropoint would make the factor exactly
one and pass ADU/s pixels off as electrons, ~7.6e3× too faint in VIS)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.eval import cutout_reconstruction
from euclid_polish.photometry import adu_per_s_to_electrons_factor
from tests._production_fixtures import FakeProductionModel

H = W = 8


def _fetch(header_cards):
    def fake_fetch(*, ra, dec, band_name, output_file, cutout_size_vis_pixels):
        hdr = fits.Header()
        for key, value in header_cards.items():
            hdr[key] = value
        fits.PrimaryHDU(np.ones((H, W), np.float32), header=hdr).writeto(output_file, overwrite=True)
        return True, None
    return fake_fetch


def _run(out_dir, model):
    return cutout_reconstruction.reconstruct_cutout_at(
        model=model, ra=1.0, dec=2.0, cutout_size_vis_pixels=H,
        out_dir=str(out_dir), render=False, checkpoint_dir="ckpt-x")


def test_a_downloaded_cutout_without_magzero_is_refused(tmp_path, monkeypatch):
    model = FakeProductionModel()
    monkeypatch.setattr(cutout_reconstruction, "fetch_cutout_at", _fetch({}))
    with pytest.raises(ValueError, match="MAGZERO"):
        _run(tmp_path / "obj", model)
    assert model.seen == []                                   # the model never sees ADU/s


def test_a_cached_cutout_with_a_non_finite_magzero_is_refused(tmp_path, monkeypatch):
    out_dir = tmp_path / "obj"
    os.makedirs(out_dir)
    for band_name in Config.LR_INPUT_BAND_NAMES:
        hdr = fits.Header()
        hdr["MAGZERO"] = "nan"
        fits.PrimaryHDU(np.ones((H, W), np.float32), header=hdr).writeto(
            os.path.join(out_dir, f"{band_name}.fits"))
        (out_dir / f"{band_name}.request.json").write_text(json.dumps(
            {"ra": 1.0, "dec": 2.0, "cutout_size_vis_pixels": H}))
    model = FakeProductionModel()
    monkeypatch.setattr(cutout_reconstruction, "fetch_cutout_at",
                        lambda *a, **k: pytest.fail("cached band FITS should be reused"))
    with pytest.raises(ValueError, match="no finite MAGZERO"):
        _run(out_dir, model)
    assert model.seen == []


def test_the_header_magzero_sets_the_electron_scale(tmp_path, monkeypatch):
    model = FakeProductionModel()
    monkeypatch.setattr(cutout_reconstruction, "fetch_cutout_at", _fetch({"MAGZERO": 24.6}))
    res = _run(tmp_path / "obj", model)
    for band_name in Config.LR_INPUT_BAND_NAMES:
        factor = adu_per_s_to_electrons_factor(24.6, Config.get_band(band_name))
        assert factor > 1.0
        assert res["bands"][band_name]["magzero"] == pytest.approx(24.6)
        assert res["bands"][band_name]["adu_to_e"] == pytest.approx(factor)
    np.testing.assert_allclose(model.seen[0][..., 0],
                               adu_per_s_to_electrons_factor(24.6, Config.get_band("VIS")), rtol=1e-6)
