"""What the reconstruction of one sky position writes: files, headers, progress and return value."""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish_lab.eval import cutout_reconstruction
from tests._production_fixtures import FakeProductionModel

BANDS = Config.LR_INPUT_BAND_NAMES
SIZE = 16


@pytest.fixture
def archive(monkeypatch):
    """Cutouts with an archive-like header."""
    def fetch(*, ra, dec, band_name, output_file, cutout_size_vis_pixels):
        header = fits.Header()
        header["EXTNAME"] = "VIS.SCI"
        header["MAGZERO"] = 24.6
        header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
        header["CRVAL1"], header["CRVAL2"] = ra, dec
        header["CRPIX1"] = header["CRPIX2"] = (cutout_size_vis_pixels + 1) / 2
        header["CDELT1"], header["CDELT2"] = -0.1 / 3600, 0.1 / 3600
        plane = np.full((cutout_size_vis_pixels,) * 2, 1.0 + BANDS.index(band_name), np.float32)
        fits.PrimaryHDU(plane, header=header).writeto(output_file, overwrite=True)
        return True, None

    monkeypatch.setattr(cutout_reconstruction, "fetch_cutout_at", fetch)


def _run(out_dir, **kwargs):
    """Reconstruct one position with a model that repeats the pixels."""
    model = FakeProductionModel(lambda lr: lr.repeat(2, 0).repeat(2, 1) / 2)
    return cutout_reconstruction.reconstruct_cutout_at(model, 150.0, 2.0, SIZE, str(out_dir), **kwargs)


def test_the_stack_and_the_sr_hold_every_band_on_the_same_sky(tmp_path, archive):
    result = _run(tmp_path, render=False, asinh_scale=50.0)
    stack, stack_header = fits.getdata(result["stack_fits_path"], header=True)
    sr, sr_header = fits.getdata(result["sr_fits_path"], header=True)
    assert stack.shape == (4, SIZE, SIZE) and sr.shape == (4, 2 * SIZE, 2 * SIZE)
    np.testing.assert_array_equal(sr[:, ::2, ::2], stack / 2)
    assert stack_header["BANDS"] == sr_header["BANDS"] == ",".join(BANDS)
    assert stack_header["BUNIT"] == sr_header["BUNIT"] == "electron"
    assert "EXTNAME" not in stack_header and "EXTNAME" not in sr_header
    assert sr_header["CDELT2"] == pytest.approx(stack_header["CDELT2"] / 2)
    assert (sr_header["CSIZE"], sr_header["ASINH"], sr_header["CKPT"]) == (SIZE, 50.0, FakeProductionModel.folder)
    assert result["metrics"]["flux_ratio_sr_over_lr"] == pytest.approx(2.0)
    assert list(result["bands"]) == list(BANDS)


def test_the_progress_counts_the_bands_the_model_and_the_outputs(tmp_path, archive):
    steps = []
    _run(tmp_path, render=False, progress=lambda *step: steps.append(step))
    assert [step for step in steps if "downloading" not in step[2]] == [
        *((k, 7, f"loading {band} cutout") for k, band in enumerate(BANDS)),
        (4, 7, "running model"), (5, 7, "rendering"), (7, 7, "saved outputs")]


def test_the_figure_is_drawn_once_per_color_regime(tmp_path, archive, monkeypatch):
    modes = []
    monkeypatch.setattr(cutout_reconstruction, "plot_reconstruction",
                        lambda *_args, **kwargs: modes.append(kwargs["rgb_mode"]))
    result = _run(tmp_path)
    assert modes == ["eye", "calibrated"]
    assert result["png_paths"] == [str(tmp_path / "eye.png"), str(tmp_path / "solar.png")]
