"""The hole percentage of the real-sky tiles beside the floor that JWST itself
gives on the same tiles: what a network is charged with is the excess."""
from __future__ import annotations

import numpy as np
import pytest

from euclid_polish_lab.eval.battery import holes, report
from euclid_polish_lab.eval.battery.common import Battery, Limits, ModelInfo, SRCache, Store
from euclid_polish_lab.eval.battery.records import SyntheticRecords

BANDS = ("VIS", "Y_E", "J_E", "H_E")


def _scene(dim_share: float) -> tuple[np.ndarray, np.ndarray]:
    """A 64 px LR band whose brightest 1 % is one 41-pixel row piece, and a JWST image on the
    SR grid in other units that is dim on ``dim_share`` of those pixels."""
    lr = np.ones((64, 64))
    lr[20:30, 10:51] = 100.0
    jwst = 7.0 * np.kron(lr, np.ones((2, 2))) / 4.0
    n = round(dim_share * 410)
    for i in range(n):
        y, x = 20 + i // 41, 10 + i % 41
        jwst[2 * y:2 * y + 2, 2 * x:2 * x + 2] *= 0.1
    return lr, jwst


def test_the_floor_is_the_hole_share_of_jwst_at_the_euclid_flux():
    lr, jwst = _scene(0.0)
    assert holes.jwst_floor(lr, jwst) == {"hole_pct": 0.0, "n_bright_px": 410}
    lr, jwst = _scene(0.1)
    floor = holes.jwst_floor(lr, jwst)
    assert floor is not None and floor["hole_pct"] == pytest.approx(10.0, abs=0.5)
    assert holes.jwst_floor(lr, np.full((128, 128), np.nan)) is None


def test_the_table_gives_the_excess_over_the_floor_beside_the_raw_value(tmp_path, monkeypatch):
    info = ModelInfo("member:member_001", "member-001", "001", "member", "m", "member_001", None, "/x", "f")
    bt = Battery(store=Store(str(tmp_path)), cache=SRCache(str(tmp_path / "sr"), lambda i, x: x), runner=None,
                 limits=Limits(), log=lambda m: None, records=SyntheticRecords(str(tmp_path), {"records_fp": ""}))
    per_band = {b: {"hole_pct": 12.0, "flux_ratio": 1.0} for b in BANDS}
    agg = {"n_tiles": 2, "per_band": per_band, "summary": {"hole_pct_mean": 12.0}}
    tiles = {"nexus/a": {"per_band": per_band}, "nexus/b": {"per_band": per_band}}
    bt.store.write(info, "holes", {"nexus": {"tiles": tiles, "summary": agg},
                                   "poster": {"tiles": {}, "summary": agg}})
    floors = {("nexus/a", b): {"hole_pct": 8.0, "n_bright_px": 300} for b in BANDS}
    floors |= {("nexus/b", b): {"hole_pct": 11.0, "n_bright_px": 100} for b in BANDS}
    monkeypatch.setattr(holes, "tile_floor", lambda ref, band: floors[ref, band])
    s = holes.summary(bt, [info])
    cell = s["models"][info.spec]["nexus"]
    assert cell["hole_pct_mean"] == 12.0
    assert cell["jwst_floor_pct"] == pytest.approx(8.75) and cell["excess_pct"] == pytest.approx(3.25)
    text = report.markdown({"holes": s}, [info], {"created": "now", "limits": ""})
    assert "| NEXUS, 13 galaxy tiles | 12.00% |" in text
    assert "| NEXUS, above what JWST itself shows | +3.25 points (floor 8.75%, 2 tiles) |" in text


def test_a_band_without_jwst_is_left_out_and_without_any_there_is_no_excess(monkeypatch):
    per_tile = {"nexus/a": {"per_band": {b: {"hole_pct": 12.0} for b in BANDS}}}
    monkeypatch.setattr(holes, "tile_floor",
                        lambda ref, band: None if band != "VIS" else {"hole_pct": 2.0, "n_bright_px": 50})
    out = holes.excess_over_floor(per_tile)
    assert out["excess_pct"] == pytest.approx(10.0) and out["floor_bands"] == 1
    monkeypatch.setattr(holes, "tile_floor", lambda ref, band: None)
    assert holes.excess_over_floor(per_tile) == {"jwst_floor_pct": None, "excess_pct": None,
                                                 "floor_tiles": 0, "floor_bands": 0}
