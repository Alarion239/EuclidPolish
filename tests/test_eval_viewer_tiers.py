"""The tiers of a saved evaluation in the viewer, those of evaluations made before single networks included."""
from __future__ import annotations

import numpy as np
from astropy.io import fits

import euclid_polish.web.helpers.viewer_data as vd


def test_saved_mean_and_spread_planes_still_open(tmp_path, monkeypatch):
    """An old evaluation may hold the average and the spread of several networks."""
    folder = tmp_path / "obj_a"
    folder.mkdir()
    for number, name in enumerate(("original_stack", "SR", "mean", "std", "pca0")):
        side = 8 if name == "original_stack" else 16
        fits.PrimaryHDU(np.full((4, side, side), number, np.float32)).writeto(folder / f"{name}.fits")
    (tmp_path / "manifest.csv").write_text("id,ok,out_subdir\nobj_a,true,obj_a\n", encoding="utf-8")
    monkeypatch.setattr(vd.Config, "EVAL_RESULTS_DIR", str(tmp_path))

    assert [tier["key"] for tier in vd._eval_meta({})["tiers"]] == ["LR", "SR", "mean", "std"]
    for tier, value in (("SR", 1), ("sr", 1), ("mean", 2), ("std", 3)):
        assert np.all(vd._eval_cube(0, tier, {})[0] == value)


def test_eval_viewer_derives_bhr_from_hr(tmp_path, monkeypatch):
    d = tmp_path / "obj_a"
    d.mkdir()
    impulse = np.zeros((4, 16, 16), np.float32)
    impulse[0, 8, 8] = 1.0
    fits.PrimaryHDU(impulse).writeto(d / "HR.fits")
    monkeypatch.setattr(vd.Config, "EVAL_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(vd, "_eval_objects", lambda: [{
        "subdir": "obj_a", "label": "a", "grade": "A",
        "tiers": ["HR", "BHR"], "plens": {}}])

    meta = vd._eval_meta({})
    hr, _ = vd._eval_cube(0, "HR", {})
    bhr, info = vd._eval_cube(0, "BHR", {})
    zero_blur, _ = vd._eval_cube(0, "BHR", {"bhr_fwhm_arcsec": "0"})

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
    monkeypatch.setattr(vd.Config, "EVAL_RESULTS_DIR", str(tmp_path))

    obj = vd._eval_objects()[0]

    assert obj["tiers"] == ["HR", "BHR"]


