"""The stamps of the synthetic evaluation: which sources they are cut around and what is written."""
from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish_lab.eval import synthetic_runner as sr
from euclid_polish_lab.eval.catalog_runner import EVAL_HR_SIZE, EVAL_LR_SIZE
from euclid_polish_lab.eval.synthetic_stamps import fitting_sources, plan_stamps
from tests._production_fixtures import FakeProductionModel


def _source(x, y, flux=1.0, kind="galaxy", **more):
    return {"type": kind, "x_pix": x, "y_pix": y, "flux_vis_e": flux, **more}


def _image(data, index=0):
    scale = 0.1 if data.shape[0] == 64 else 0.05
    return Image(data=data.astype(np.float32), pixel_scale_arcsec=scale,
                 band_names=Config.LR_INPUT_BAND_NAMES, is_clean=False, index=index)


@pytest.fixture
def one_field(monkeypatch):
    """One field of 64 LR pixels whose sources the test sets, with a point of one electron at its center."""
    sources: list[dict] = []
    truth = np.zeros((128, 128, 4))
    truth[64, 64, 0] = 1.0
    monkeypatch.setattr(sr, "read_images", lambda path, num_images=0: [
        _image(np.zeros((64, 64, 4)) if "dirty" in str(path) else truth)])
    monkeypatch.setattr(sr, "read_sources", lambda _path: {0: sources})
    return sources


def _run(tmp_path, n, model):
    return sr.run_synthetic_eval(str(tmp_path / "eval"), n=n, model=model, records_dir=str(tmp_path),
                                 on_progress=lambda *a: None, log=lambda *a: None)


def test_stamps_fit_in_the_field_and_the_brightest_source_comes_first():
    good, bright = _source(64.0, 64.0, 10.0), _source(40.0, 90.0, 50.0)
    sources = [good, bright, _source(64.0, 64.0, 1e3, off_field=True), _source(20.0, 64.0, 1e9),
               _source(64.0, 64.0, 1e9, kind="lens"), _source(64.0, 64.0, None)]
    assert fitting_sources(sources, "galaxy", field=128, m=64) == [bright, good, sources[-1]]


def test_fields_take_turns_until_every_group_is_full():
    log: list[str] = []
    sources = {0: [_source(64.0, 64.0, 5.0), _source(64.0, 60.0, 9.0), _source(60.0, 60.0, 1.0)],
               4: [_source(64.0, 64.0, 2.0)], 7: []}
    plan = plan_stamps(sources, 3, field=128, m=64, seed=0, log=log.append)
    assert [(stamp.id, stamp.source["flux_vis_e"]) for stamp in plan] == [
        ("syn-gal_0000_0", 9.0), ("syn-gal_0000_1", 5.0), ("syn-gal_0004_0", 2.0)]
    assert log == ["syn-lens: 0/3 stamps across 0 field(s) — short of target (brightest taken first)",
                   "syn-gal: 3/3 stamps across 2 field(s) (brightest first)"]


def test_every_image_of_a_stamp_has_four_bands(tmp_path, one_field):
    one_field.append(_source(64.0, 64.0, kind="lens"))
    result = _run(tmp_path, 1, FakeProductionModel())
    assert (result["n_ok"], result["groups"]) == (1, {"syn-lens": 1})
    folder = tmp_path / "eval" / "syn-lens_0000_0"
    planes = {}
    for name, side in (("HR", EVAL_HR_SIZE), ("BHR", EVAL_HR_SIZE), ("SR", EVAL_HR_SIZE),
                       ("original_stack", EVAL_LR_SIZE)):
        with fits.open(folder / f"{name}.fits") as hdul:
            planes[name] = np.asarray(hdul[0].data)
            assert planes[name].shape == (4, side, side)
            assert hdul[0].header["BANDS"] == "VIS,Y_E,J_E,H_E"
            assert hdul[0].header.get("TARGFWH") == (Config.TARGET_PSF_FWHM_ARCSEC if name == "BHR" else None)
    center = EVAL_HR_SIZE // 2
    assert planes["HR"][0, center, center] == 1.0
    assert planes["BHR"][0, center, center] < 1.0
    assert json.loads((folder / "members.json").read_text()) == FakeProductionModel().identity


def test_a_field_with_several_stamps_is_reconstructed_once(tmp_path, one_field):
    one_field += [_source(64.0, 64.0, 10.0), _source(60.0, 70.0, 100.0), _source(70.0, 60.0, 50.0)]
    model = FakeProductionModel()
    assert _run(tmp_path, 3, model)["n_ok"] == 3
    assert len(model.seen) == 1
    for rank in (0, 1, 2):
        assert (tmp_path / "eval" / f"syn-gal_0000_{rank}" / "SR.fits").exists()


def test_the_record_of_an_earlier_model_is_replaced(tmp_path, one_field):
    one_field.append(_source(64.0, 64.0, kind="lens"))
    folder = tmp_path / "eval" / "syn-lens_0000_0"
    folder.mkdir(parents=True)
    (folder / "members.json").write_text('{"member_labels": ["1·psnr", "2·psnr"], "run_labels": ["1·psnr"]}')
    _run(tmp_path, 1, FakeProductionModel())
    assert json.loads((folder / "members.json").read_text())["member_labels"] == ["238·psnr"]


def test_a_stamp_that_is_too_small_is_dropped(tmp_path, one_field):
    one_field.append(_source(75.0, 64.0))         # its LR stamp ends one pixel outside the field
    result = _run(tmp_path, 1, FakeProductionModel())
    assert (result["n_ok"], result["n_skip"]) == (0, 1)
    assert result["rows"][0]["error"] == "stamp below 53×53 LR / 106×106 SR/HR"
    assert not (tmp_path / "eval" / "syn-gal_0000_0").exists()


def test_a_failing_field_does_not_stop_the_run(tmp_path, one_field):
    def broken(_lr):
        raise ValueError("out of memory")

    one_field += [_source(64.0, 64.0), _source(60.0, 64.0)]
    result = _run(tmp_path, 2, FakeProductionModel(broken))
    assert [row["error"] for row in result["rows"]] == ["ValueError: out of memory"] * 2
