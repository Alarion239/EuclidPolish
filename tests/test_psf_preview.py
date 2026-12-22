from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.psf import PSF, PSFSet
from euclid_polish_lab.web.helpers import fits_render, viewer_data
from euclid_polish_lab.web.viewer import psf_clusters
from scripts import benchmark_forward_onthefly, inspect_psf_rotation


def _write_psf(path, *, side=8):
    data = np.zeros((side, side), dtype=np.float32)
    data[side // 2, side // 2] = 1.0
    hdu = fits.PrimaryHDU(data)
    hdu.header["PXSCALE"] = 0.05
    hdu.header["FWHM"] = 0.2
    hdu.header["NPSF"] = 3
    hdu.writeto(path)


def test_psf_viewer_warp_is_replayable_and_flux_preserving(tmp_path, monkeypatch):
    side = 31
    yy, xx = np.indices((side, side), dtype=np.float32)
    data = np.exp(-((yy - 15) ** 2 + (xx - 15) ** 2) / (2 * 2.2 ** 2))
    data /= data.sum()
    path = tmp_path / "vis_psf.fits"
    fits.PrimaryHDU(data.astype(np.float32)).writeto(path)
    monkeypatch.setattr(psf_clusters, "_band_files", lambda: {"VIS": str(path)})
    monkeypatch.setattr(psf_clusters, "_preview_warp_settings", lambda: (20.0, 3.0))

    nominal, _ = psf_clusters._cube(0, "VIS", {})
    warped_a, info_a = psf_clusters._cube(
        0, "VIS", {"psf_warp": "1", "psf_warp_seed": "17"},
    )
    warped_b, _ = psf_clusters._cube(
        0, "VIS", {"psf_warp": "1", "psf_warp_seed": "17"},
    )

    assert np.array_equal(warped_a, warped_b)
    assert not np.array_equal(warped_a, nominal)
    assert float(warped_a.sum()) == pytest.approx(float(nominal.sum()), rel=1e-6)
    assert "warped alpha=" in info_a["label"]
    assert info_a["label"].encode("latin-1")


def _signed_file(path) -> None:
    """One kernel with wing noise of both signs, marked as signed."""
    yy, xx = np.indices((31, 31), dtype=np.float32)
    data = np.exp(-((yy - 15) ** 2 + (xx - 15) ** 2) / (2 * 2.2 ** 2)) / 30.0
    data += np.random.default_rng(1).normal(0.0, 1e-3, data.shape)
    PSFSet.from_psfs([PSF(data.astype(np.float32), 0.05, signed=True)]).save(str(path.parent), path.name)


def test_a_warp_and_a_crop_keep_the_negative_pixels_of_signed_kernels(tmp_path, monkeypatch):
    """Clipping them would show a halo that training does not have."""
    path = tmp_path / "signed.fits"
    _signed_file(path)
    monkeypatch.setattr(psf_clusters, "_band_files", lambda: {"VIS": str(path)})
    monkeypatch.setattr(psf_clusters, "_preview_warp_settings", lambda: (5.0, 3.0))
    warped, _ = psf_clusters._cube(0, "VIS", {"psf_warp": "1", "psf_warp_seed": "17"})
    assert warped.min() < 0.0
    kernel = inspect_psf_rotation._load_psf(str(path), 1)
    assert kernel.signed
    assert benchmark_forward_onthefly._crop_kernel(kernel, 10).signed
