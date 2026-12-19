"""scripts/infer_euclid_cutout.py reconstructs through the production model.

By default the script loads ``load_eval_ensemble`` and writes a 4-band SR cube
whose header names the combiner and members; ``--model`` runs one model folder
and ``--files`` reads local cutouts. The archive download is faked.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

import scripts.infer_euclid_cutout as infer
from euclid_polish.config import Config
from euclid_polish.image import Image, Role

SIDE = 8


class _FakeEnsemble:
    member_labels = ["170·psnr", "171·psnr", "195·psnr"]
    run_labels = ["170·psnr", "195·psnr"]
    combiner_kind = "spatial_gate"
    n_members, n_run = 3, 2
    label = "spatial gate (convolutional, convex) over 2 of 3 STARFULL models"

    def member_arrays(self, lr):
        up = np.repeat(np.repeat(np.asarray(lr, np.float32), 2, 0), 2, 1)
        return np.stack([up, 3.0 * up])

    def combine(self, members, lr):
        return members.mean(axis=0)


def _fake_fetch(*, ra, dec, band_name, output_file, cutout_size_vis_pixels):
    header = fits.Header()
    header["MAGZERO"] = 24.5
    data = np.full((SIDE, SIDE), 1.0 + Config.LR_INPUT_BAND_NAMES.index(band_name),
                   dtype=np.float32)
    fits.PrimaryHDU(data, header=header).writeto(output_file, overwrite=True)
    return True, None


@pytest.fixture
def loads(monkeypatch):
    calls: list[tuple] = []

    def fake_load(base_dir=None, num_res_blocks=None, *, log=None, **_kw):
        calls.append((base_dir, num_res_blocks))
        return _FakeEnsemble()

    monkeypatch.setattr(infer, "fetch_cutout_at", _fake_fetch)
    monkeypatch.setattr(infer, "load_eval_ensemble", fake_load)
    return calls


def test_reconstructs_with_the_production_ensemble(loads, tmp_path):
    rc = infer.main(["--ra", "150.1", "--dec", "2.2", "--vis-pixels", str(SIDE),
                     "--ensemble-dir", "/x/ensemble", "--out-dir", str(tmp_path)])

    assert rc == 0
    assert loads == [("/x/ensemble", Config.DEFAULT_NUM_RES_BLOCKS)]
    with fits.open(tmp_path / "SR.fits") as hdul:
        sr, header = hdul[0].data, hdul[0].header
    # A 4-band cube, one plane per band (band 0 = VIS), at 2× the LR side;
    # the production combine of the two members that ran (mean of x and 3x).
    assert sr.shape == (len(Config.LR_INPUT_BAND_NAMES), 2 * SIDE, 2 * SIDE)
    with fits.open(tmp_path / "original_stack.fits") as hdul:
        stack = hdul[0].data
    assert np.allclose(sr[:, ::2, ::2], 2.0 * stack)
    assert header["BANDS"] == ",".join(Config.LR_INPUT_BAND_NAMES)
    assert header["COMBINER"] == "spatial_gate"
    assert header["MEMBERS"] == "170.psnr,171.psnr,195.psnr"
    assert header["RUNMEMB"] == "170.psnr,195.psnr"
    assert header["MODEL"].startswith("spatial gate")


def test_default_ensemble_location_and_no_checkpoint_flag(loads, tmp_path):
    assert infer.main(["--ra", "1", "--dec", "2", "--vis-pixels", str(SIDE),
                       "--out-dir", str(tmp_path)]) == 0
    assert loads == [(None, Config.DEFAULT_NUM_RES_BLOCKS)]   # registry default
    with pytest.raises(SystemExit):
        infer.parse_args(["--ra", "1", "--dec", "2", "--ckpt-dir", "ckpt/wdsr"])


def test_plain_mean_fallback_is_recorded(loads, tmp_path, monkeypatch):
    monkeypatch.setattr(_FakeEnsemble, "combiner_kind", None)
    assert infer.main(["--ra", "1", "--dec", "2", "--vis-pixels", str(SIDE),
                       "--out-dir", str(tmp_path)]) == 0
    assert fits.getheader(tmp_path / "SR.fits")["COMBINER"] == "member_mean"


def _write_cutouts(folder, bands=Config.LR_INPUT_BAND_NAMES, blank=False):
    args = []
    for band in bands:
        header = fits.Header()
        header.update({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 4.0, "CRPIX2": 4.0,
                       "CRVAL1": 150.0, "CRVAL2": 2.0, "CD1_1": -2.777777777778e-05,
                       "CD2_2": 2.777777777778e-05, "MAGZERO": 24.5, "PPLANID": "keep-me"})
        data = np.full((SIDE, SIDE), 1.0 + Config.LR_INPUT_BAND_NAMES.index(band), np.float32)
        if blank:
            data[2, 3] = np.nan
        path = folder / f"in_{band}.fits"
        fits.PrimaryHDU(data, header=header).writeto(path)
        args.append(f"{band}={path}")
    return args


def test_files_replace_the_download(loads, tmp_path, monkeypatch):
    monkeypatch.setattr(infer, "fetch_cutout_at", lambda **_k: pytest.fail("must not download"))
    out = tmp_path / "out"
    assert infer.main(["--files", *_write_cutouts(tmp_path, blank=True), "--out-dir", str(out)]) == 0
    assert len(loads) == 1
    with fits.open(out / "original_stack.fits") as hdul:
        stack, header = hdul[0].data, hdul[0].header
    assert np.isnan(stack[:, 2, 3]).all() and np.isnan(stack).sum() == 4      # the input is kept as it is
    assert header["PPLANID"] == "keep-me" and header["CRPIX1"] == 4.0
    with fits.open(out / "SR.fits") as hdul:
        sr, header = hdul[0].data, hdul[0].header
    assert np.isfinite(sr).all() and (sr[:, 4:6, 6:8] == 0).all()             # blank pixels enter as 0
    assert header["CRPIX1"] == 7.5 and header["PC2_2"] == pytest.approx(2.777777777778e-05 / 2)


def test_one_model_folder_replaces_the_ensemble(tmp_path, monkeypatch):
    class _Model:
        def __call__(self, image):
            assert image.role is Role.REAL and image.band_names == ("VIS",)
            return Image(data=np.ones((2 * SIDE, 2 * SIDE, 1), np.float32), pixel_scale_arcsec=0.05,
                         band_names=("VIS",), is_clean=True, role=Role.SR)

    monkeypatch.setattr(infer, "load_eval_ensemble", lambda *a, **k: pytest.fail("must not load"))
    monkeypatch.setattr(infer, "load_model", lambda path: _Model() if path == "runs/mine" else None)
    out = tmp_path / "out"
    assert infer.main(["--model", "runs/mine", "--files", *_write_cutouts(tmp_path, ("VIS",)),
                       "--out-dir", str(out)]) == 0
    with fits.open(out / "SR.fits") as hdul:
        assert hdul[0].data.shape == (1, 2 * SIDE, 2 * SIDE)
        assert hdul[0].header["MODEL"] == "runs/mine" and hdul[0].header["BANDS"] == "VIS"


@pytest.mark.parametrize("argv, message", [
    ([], "give a position"),
    (["--ra", "1"], "give a position"),
    (["--ra", "1", "--dec", "2", "--files", "VIS=a.fits"], "one or the other"),
    (["--files", "vis.fits"], "expects BAND=PATH"),
    (["--files", "K=k.fits"], "one of VIS, Y_E, J_E, H_E"),
])
def test_bad_arguments_are_explained(argv, message, capsys):
    with pytest.raises(SystemExit):
        infer.parse_args(argv)
    assert message in capsys.readouterr().err


def test_missing_band_for_the_ensemble_is_an_error(loads, tmp_path, capsys):
    argv = ["--files", *_write_cutouts(tmp_path, ("VIS",)), "--out-dir", str(tmp_path / "out")]
    assert infer.main(argv) == 1
    assert "no file for band Y_E, J_E, H_E" in capsys.readouterr().out
