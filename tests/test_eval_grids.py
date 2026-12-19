"""The LR baseline of the synthetic evaluation and its figure."""
from __future__ import annotations

import csv

import numpy as np
import pytest
from matplotlib.figure import Figure

from euclid_polish.config import Config
from euclid_polish.eval import synthetic_runner, transformation_summary
from euclid_polish.eval.catalog_runner import MANIFEST_COLS, write_manifest_upsert
from euclid_polish.eval.grids import METRICS_VERSION, lr_on_sr_grid


@pytest.mark.parametrize("shape", [(3, 5), (3, 5, 4)])
def test_lr_on_sr_grid_shares_the_flux_of_each_pixel(shape):
    lr = np.random.default_rng(0).uniform(0, 100, shape).astype(np.float32)
    out = lr_on_sr_grid(lr, 2)

    assert out.shape == (6, 10, *shape[2:]) and out.dtype == np.float32
    np.testing.assert_allclose(out[2:4, 4:6].sum(axis=(0, 1)), lr[1, 2], rtol=1e-6)
    np.testing.assert_allclose(out.sum(axis=(0, 1)), lr.sum(axis=(0, 1)), rtol=1e-5)
    np.testing.assert_array_equal(lr_on_sr_grid(lr, 1), lr)


def test_lr_on_sr_grid_rejects_bad_arguments():
    with pytest.raises(ValueError, match="factor"):
        lr_on_sr_grid(np.ones((2, 2)), 0)
    with pytest.raises(ValueError, match="factor"):
        lr_on_sr_grid(np.ones((2, 2)), 1.5)
    with pytest.raises(ValueError, match="shape"):
        lr_on_sr_grid(np.ones(4), 2)


class _Record:
    def __init__(self, data):
        self.index, self.data = 0, data


class _TruthModel:
    """Returns the truth, as a single-model production run."""

    member_labels = run_labels = ("00·psnr",)
    n_members = 1
    combiner_kind = None

    def __init__(self, sr):
        self.sr = sr

    def member_arrays(self, _lr):
        return self.sr[None]


def test_a_flat_sky_gives_a_near_perfect_lr_baseline(tmp_path, monkeypatch):
    """An LR pixel holds four HR pixels of light, so a flat sky of 10 electrons
    per HR pixel is 40 per LR pixel and the two images agree."""
    monkeypatch.setattr(Config, "VIS_DIR", str(tmp_path / "vis"))
    monkeypatch.setattr(Config, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "ckpt" / "wdsr"))
    truth = np.full((128, 128, 4), 10.0, np.float32)
    monkeypatch.setattr(synthetic_runner, "read_images", lambda path, num_images=0: [
        _Record(np.full((64, 64, 4), 40.0, np.float32) if "dirty" in str(path) else truth.copy())])
    monkeypatch.setattr(synthetic_runner, "read_sources", lambda _path: {
        0: [{"type": "lens", "x_pix": 64.0, "y_pix": 64.0, "flux_vis_e": 1.0}]})

    result = synthetic_runner.run_synthetic_eval(
        str(tmp_path / "run"), n=1, model=_TruthModel(truth), records_dir=str(tmp_path),
        on_progress=lambda *a: None, log=lambda *a: None)

    (row,) = result["rows"]
    assert row["ok"], row["error"]
    assert row["psnr_lr_hr"] == pytest.approx(row["psnr_sr_hr"], abs=1.0)
    assert row["psnr_lr_hr"] > 150.0
    assert row["metrics_version"] == METRICS_VERSION


def _rows(tmp_path, *versions):
    path = tmp_path / "run" / "manifest.csv"
    write_manifest_upsert(str(path), [
        {"id": f"s{i}", "grade": "syn-gal", "ok": True, "out_subdir": f"s{i}",
         "flux_ratio_sr_over_lr": 1.0, "psnr_lr_hr": 100.0 + i, "psnr_sr_hr": 120.0,
         **({} if version is None else {"metrics_version": version})}
        for i, version in enumerate(versions)])
    return path


def _figure_texts(tmp_path, monkeypatch):
    """Draw the summary and return its first panel's title and texts."""
    seen = {}

    def inspect(figure, *_args, **_kwargs):
        panel = figure.axes[0]
        seen["title"] = panel.get_title()
        seen["texts"] = " ".join(t.get_text() for t in panel.texts)
        seen["points"] = sum(len(c.get_offsets()) for c in panel.collections)

    monkeypatch.setattr(Figure, "savefig", inspect)
    assert transformation_summary.render_transformation_summary(
        str(tmp_path / "run"), str(tmp_path / "out.png"))
    return seen


def test_summary_leaves_out_rows_with_the_old_baseline(tmp_path, monkeypatch):
    path = _rows(tmp_path, None, METRICS_VERSION, METRICS_VERSION)
    with open(path, newline="") as handle:
        assert csv.DictReader(handle).fieldnames == list(MANIFEST_COLS)

    seen = _figure_texts(tmp_path, monkeypatch)
    assert seen["points"] == 2
    assert "2/2" in seen["title"] and "1 outdated" in seen["title"]


def test_summary_of_an_old_manifest_asks_for_a_new_run(tmp_path, monkeypatch):
    _rows(tmp_path, None, None)
    seen = _figure_texts(tmp_path, monkeypatch)
    assert seen["points"] == 0
    assert "outdated" in seen["texts"]
