"""The grid rows of the model battery come from the stored per-window scores, and
they are withheld when the rows without a network are away from their known values."""
from __future__ import annotations

import json

import numpy as np
import pytest

from euclid_polish_lab.eval.battery import figures, grid, recompute_grid, report
from euclid_polish_lab.eval.battery.common import ModelInfo, Store

ORIGINS = np.array(grid.stride_origins(grid.TILE, grid.TILE))
N = len(ORIGINS)


def _protocol(border: int) -> list[int]:
    last = grid.TILE - border - grid.W
    return [i for i, (y, x) in enumerate(ORIGINS)
            if border <= y <= last and border <= x <= last and (y - border) % 64 == 0 == (x - border) % 64]


def _stats(share: float, border: int, units: int = 40, bands: int = 4) -> dict:
    """Stored statistics with ``share`` of the protocol windows at z = 4, plus the garbage rows that runs
    made on the cluster hold in their second code path."""
    z = np.zeros((units, N, bands))
    index = _protocol(border)
    flat = np.zeros((units, len(index), bands)).reshape(-1)
    flat[: round(share * flat.size)] = 4.0
    z[:, index, :] = flat.reshape(units, len(index), bands)
    garbage = np.full((units, 6, 6, bands), 1e24)
    return {"z_e": z, "amp_e": np.ones_like(z), "valid": np.ones((units, N), bool),
            "mean": np.full((units, N, bands), 2.0), "pz32": garbage, "pz0": garbage,
            "pvalid32": np.ones((units, 6, 6), bool)}


def _inputs(lr_share: float = 0.02, truth_share: float = 0.019) -> tuple[dict, dict, dict, dict, dict]:
    jwst = _stats(0.007, 32, bands=1)
    refs = {"lr_real": _stats(lr_share, 32), "lr_syn": _stats(lr_share, 0),
            "truth_syn": _stats(truth_share, 0), "jwst_real": jwst,
            "white_real": _stats(0.004, 32), "white_syn": _stats(0.004, 0)}
    arrays = {"origins": ORIGINS, "out_real": np.zeros((40, N), bool), "out_syn": np.zeros((40, N), bool)}
    catalogue = {"star_near": np.zeros((40, N), bool), "gal_in": np.ones((40, N), bool)}
    meta = {"sigma_lr_real": [4.0] * 4, "sigma_lr_syn": [4.0] * 4, "tiles": [0] * 40, "fields": [0] * 40}
    models = {"member:member_001": {"real": _stats(0.022, 32), "syn": _stats(0.087, 0)}}
    return meta, arrays, catalogue, refs, models


def test_the_protocol_windows_are_the_non_overlapping_ones():
    assert len(grid.protocol_windows(ORIGINS, 32)) == 36 and len(grid.protocol_windows(ORIGINS, 0)) == 49
    assert list(grid.protocol_windows(ORIGINS, 32)) == _protocol(32)


def test_the_scores_for_scripts_are_those_of_the_detector_window_by_window():
    image = np.random.default_rng(2).normal(size=(200, 146, 2)).astype(np.float32)
    for border in (0, 5):
        found = grid.protocol_z(image, border)
        assert found.shape == ((200 - 2 * border) // 64, (146 - 2 * border) // 64, 2)
        cropped = image[border:200 - border, border:146 - border]
        np.testing.assert_allclose(found, grid.detector().zscore(cropped[None]).numpy()[0], atol=1e-3)


def test_grid_rows_come_from_the_per_window_scores_and_not_from_stored_garbage():
    out = grid.summarize(*_inputs(), ["member:member_001"])
    row = out["models"]["member:member_001"]
    assert row["real3"] == pytest.approx(0.022, abs=2e-4) and row["syn3"] == pytest.approx(0.087, abs=2e-4)
    assert out["references"]["lr"]["real3"] == pytest.approx(0.02, abs=2e-4)
    assert out["references"]["truth"]["syn3"] == pytest.approx(0.019, abs=2e-4)
    assert out["refused"] == []


@pytest.mark.parametrize("share, value", [(0.397, "39.7%"), (0.0, "0.0%")])
def test_grid_rows_are_withheld_when_a_row_without_a_network_is_off(share, value):
    out = grid.summarize(*_inputs(lr_share=share), ["member:member_001"])
    assert out["models"] == {} and out["references"] == {} and out["vs_baseline"] == {}
    said = " / ".join(out["refused"])
    assert "Euclid input, real sky" in said and value in said and "truth" not in said


def test_the_report_says_that_the_grid_rows_are_withheld():
    info = ModelInfo("member:member_001", "member-001", "001", "member", "m", "member_001", None, "/x", "f")
    s = {"grid": grid.summarize(*_inputs(truth_share=0.294), [info.spec])}
    text = report.markdown(s, [info], {"created": "now", "limits": ""})
    assert "Grid rows withheld" in text and "truth, synthetic" in text and "29.4%" in text
    assert "real sky (NEXUS clean tiles)" not in text


def _battery_folder(tmp_path):
    """A stored battery run whose own grid rows are garbage and whose per-window scores are right."""
    meta, arrays, catalogue, refs, models = _inputs()
    folder = tmp_path / "runs" / "run_1"
    store = Store(str(folder))
    store.write(None, "grid_prep", {k: meta[k] for k in ("sigma_lr_real", "sigma_lr_syn", "tiles", "fields")},
                arrays)
    store.write(None, "grid_catalogue", {}, catalogue)
    for name, value in refs.items():
        store.write(None, f"grid_ref_{name}", {}, value)
    info = ModelInfo("member:member_001", "member-001", "001", "member", "m", "member_001", None, "/x", "f")
    stored = models[info.spec]
    store.write(info, "grid", {}, {f"{dom}_{k}": v for dom, s in stored.items() for k, v in s.items()})
    old = {"meta": {"created": "then", "models": [info.__dict__]},
           "grid": {"models": {info.spec: {"real3": 0.392}}, "references": {"lr": {"real3": 0.397}}}}
    (folder / "battery.json").write_text(json.dumps(old))
    return folder


def _contents(folder) -> dict:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_a_stored_run_gets_corrected_rows_in_a_new_folder_and_is_not_changed(tmp_path, capsys):
    folder = _battery_folder(tmp_path)
    before = _contents(folder)
    assert recompute_grid.main([str(tmp_path / "runs"), "--out", str(tmp_path / "out")]) == 0
    assert _contents(folder) == before
    assert (tmp_path / "out/run_1/battery.json").read_bytes() == before["battery.json"]
    new = json.loads((tmp_path / "out/run_1/grid_rows.json").read_text())
    assert new["grid"]["models"]["member:member_001"]["real3"] == pytest.approx(0.022, abs=2e-4)
    assert new["stored"]["member:member_001"]["real3"] == 0.392
    assert "run_1" in capsys.readouterr().out


def test_a_run_without_stored_scores_is_named_and_the_output_stays_outside_the_input(tmp_path, capsys):
    folder = _battery_folder(tmp_path)
    (folder / "models/member-001/grid.npz").unlink()
    assert recompute_grid.main([str(folder), "--out", str(tmp_path / "out")]) == 0
    assert "not recomputed" in capsys.readouterr().out
    assert not (tmp_path / "out/run_1/grid_rows.json").exists()
    with pytest.raises(SystemExit):
        recompute_grid.main([str(folder), "--out", str(folder / "new")])


def test_a_stored_report_is_never_written_over(tmp_path, capsys):
    folder = _battery_folder(tmp_path)
    before = _contents(folder)
    with pytest.raises(SystemExit):                             # the target is the run itself
        recompute_grid.main([str(folder), "--out", str(tmp_path / "runs")])
    assert "run_1" in capsys.readouterr().err and _contents(folder) == before
    for name in ("battery.json", "grid_rows.json"):
        out = tmp_path / f"out_{name}"
        (out / "run_1").mkdir(parents=True)
        (out / "run_1" / name).write_text("mine")
        with pytest.raises(SystemExit):
            recompute_grid.main([str(tmp_path / "runs"), "--out", str(out)])
        assert _contents(out) == {f"run_1/{name}": b"mine"}


def test_one_taken_target_stops_the_tool_before_it_writes_any(tmp_path):
    _battery_folder(tmp_path)
    (tmp_path / "runs/run_1").rename(tmp_path / "runs/run_2")
    _battery_folder(tmp_path)
    (tmp_path / "out/run_2").mkdir(parents=True)
    (tmp_path / "out/run_2/battery.json").write_text("mine")
    with pytest.raises(SystemExit):
        recompute_grid.main([str(tmp_path / "runs"), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out/run_1").exists()


def test_withheld_rows_have_no_figure_either(tmp_path):
    tests = ["grid", "growth"]
    names = [name for name, _job in figures.jobs(None, [], {"grid": {"refused": []}}, str(tmp_path), tests)]
    assert [name for name in names if name.startswith("grid")] == ["grid real VIS", "grid real H",
                                                                    "grid synthetic VIS"]
    withheld = {"grid": {"refused": ["Euclid input, real sky: 39.7%"]}}
    names = [name for name, _job in figures.jobs(None, [], withheld, str(tmp_path), tests)]
    assert not [name for name in names if name.startswith("grid")] and "curve of growth" in names
