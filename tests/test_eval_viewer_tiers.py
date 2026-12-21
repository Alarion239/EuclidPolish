"""The tiers of a saved evaluation in the viewer, those of evaluations made before single networks included."""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

import euclid_polish_lab.web.helpers.viewer_data as vd
from euclid_polish.config import Config
from euclid_polish_lab.web.viewer import evaluation


def test_a_saved_mean_still_opens_and_a_saved_spread_is_not_a_tier(tmp_path, monkeypatch):
    """An old evaluation may hold the average and the spread of several networks."""
    folder = tmp_path / "obj_a"
    folder.mkdir()
    for number, name in enumerate(("original_stack", "SR", "mean", "std", "pca0")):
        side = 8 if name == "original_stack" else 16
        fits.PrimaryHDU(np.full((4, side, side), number, np.float32)).writeto(folder / f"{name}.fits")
    (tmp_path / "manifest.csv").write_text("id,ok,out_subdir\nobj_a,true,obj_a\n", encoding="utf-8")
    monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(tmp_path))

    assert [tier["key"] for tier in evaluation._meta({})["tiers"]] == ["LR", "SR", "mean"]
    for tier, value in (("SR", 1), ("sr", 1), ("mean", 2)):
        assert np.all(evaluation._cube(0, tier, {})[0] == value)
    with pytest.raises(vd.ViewerError, match="std not available"):
        evaluation._cube(0, "std", {})


def test_eval_viewer_derives_bhr_from_hr(tmp_path, monkeypatch):
    d = tmp_path / "obj_a"
    d.mkdir()
    impulse = np.zeros((4, 16, 16), np.float32)
    impulse[0, 8, 8] = 1.0
    fits.PrimaryHDU(impulse).writeto(d / "HR.fits")
    monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(evaluation, "_listed_objects", lambda: [{
        "subdir": "obj_a", "label": "a", "grade": "A",
        "tiers": ["HR", "BHR"], "plens": {}}])

    meta = evaluation._meta({})
    hr, _ = evaluation._cube(0, "HR", {})
    bhr, info = evaluation._cube(0, "BHR", {})
    zero_blur, _ = evaluation._cube(0, "BHR", {"bhr_fwhm_arcsec": "0"})

    assert [tier["key"] for tier in meta["tiers"]] == ["HR", "BHR"]
    assert hr[8, 8, 0] == 1.0
    assert bhr[8, 8, 0] < hr[8, 8, 0]
    np.testing.assert_array_equal(zero_blur, hr)
    assert "BHR (blurred HR)" in info["label"]


def test_eval_objects_add_bhr_whenever_hr_exists(tmp_path, monkeypatch):
    d = tmp_path / "obj_a"
    d.mkdir()
    fits.PrimaryHDU(np.zeros((4, 16, 16), np.float32)).writeto(d / "HR.fits")
    (tmp_path / "manifest.csv").write_text(
        "id,ok,out_subdir\nobj_a,true,obj_a\n", encoding="utf-8",
    )
    monkeypatch.setattr(Config, "EVAL_RESULTS_DIR", str(tmp_path))

    obj = evaluation._listed_objects()[0]

    assert obj["tiers"] == ["HR", "BHR"]


