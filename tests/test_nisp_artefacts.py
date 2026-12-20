"""Single-band NISP artefacts in live training (2026-12-10): real DR1 stamps
pasted into the LR input, then the viewer's own mask, so the model is trained
on what the viewer gives it (sky/observation/nisp_artefacts.py). That the
training mask equals the viewer's is tested in test_viewer_artefact_mask.py."""
from __future__ import annotations

import json

import numpy as np
import pytest

from euclid_polish import ensemble as ens_mod
from euclid_polish.ensemble import EnsembleModel, MemberTrainSpec
from euclid_polish.psf.psf_library import load_all_band_psf_sets
from euclid_polish.sky.observation import nisp_artefacts as na
from euclid_polish.training.forward_onthefly import OnTheFlyForward
from euclid_polish.training.members import _continue_identity
from scripts.train_ensemble import build_specs, parse_args
from tests.test_galaxy_blur import KW, _Recorder


def _sky(n=256, seed=0):
    rng = np.random.default_rng(seed)
    sig = np.array([8.0, 0.8, 0.9, 0.9], np.float32)
    return (rng.normal(0, 1, (n, n, 4)) * sig).astype(np.float32), sig


def test_library_is_real_and_injection_lands_in_one_nisp_band():
    lib = na.load_library()
    assert lib.n > 10000 and set(np.unique(lib.band)) == {1, 2, 3}
    assert np.all(np.isfinite(lib.values)) and np.all(lib.values >= 0)
    assert np.all(lib.density > 0) and 30 < np.median(lib.density) < 300
    peaks = np.array([lib.stamp(k).max() for k in range(lib.n)])
    assert np.all(peaks >= na.ARTEFACT_SIGMA * 0.999) and np.percentile(peaks, 99) > 50   # float16

    lr, sig = _sky(512)
    lr[100:120, 100:120, 3] = 0                                 # a blank patch
    rng = np.random.default_rng(4)
    out = lib.inject(lr, rng)
    d = out - lr
    assert np.all(d[..., 0] == 0) and np.all(d >= 0)            # VIS untouched, light only added
    assert np.all(out[100:120, 100:120, 3] == 0)                # blanks stay blank
    assert d[..., 1:].max() > 5 * sig[1:].min()
    masked, m = na.mask_field(out)
    # The mask catches what was pasted, where no stamp in another band overlaps
    # (there the light is in two bands and stays, as it would on real sky).
    alone = (d > 0).sum(-1) == 1
    hit = (d[..., 1:] > 10 * sig[1:]) & alone[..., None]
    assert hit.sum() > 5 and m[..., 1:][hit].mean() > 0.9


def test_off_and_mask_draw_nothing_real_draws():
    sets = load_all_band_psf_sets(psf_dir="/nonexistent_dir_for_test")
    lr, _ = _sky(128)
    lr[40, 40, 3] += 200.0                                       # a hot pixel in H only
    off = OnTheFlyForward(sets, **KW)
    assert off.nisp_artefacts == "off"
    rng = np.random.default_rng(0)
    assert off._nisp_artefacts(lr, rng) is lr
    mask = OnTheFlyForward(sets, nisp_artefacts_mode="mask", **KW)
    out = mask._nisp_artefacts(lr, rng)
    assert rng.random() == np.random.default_rng(0).random()    # no draw when off or mask-only
    assert out[40, 40, 3] == 0 and np.array_equal(out[..., 0], lr[..., 0])
    real = OnTheFlyForward(sets, nisp_artefacts_mode="real", **KW)
    a = real._nisp_artefacts(lr, np.random.default_rng(5))
    b = real._nisp_artefacts(lr, np.random.default_rng(5))
    assert np.array_equal(a, b) and a[40, 40, 3] == 0
    with pytest.raises(ValueError):
        OnTheFlyForward(sets, nisp_artefacts_mode="maybe", **KW)


def test_spec_cli_continue_and_origin(tmp_path, monkeypatch):
    member = {"forward_onthefly": True, "nisp_artefacts": "real"}
    spec = build_specs(parse_args(["--count", "1", "--steps", "10", "--member-spec", json.dumps([member])]),
                       str(tmp_path / "e1"))[0]
    assert spec.nisp_artefacts == "real"
    assert build_specs(parse_args(["--count", "1", "--steps", "10"]),
                       str(tmp_path / "e3"))[0].nisp_artefacts == "off"
    for bad in ({**member, "nisp_artefacts": "yes"}, {"nisp_artefacts": "real"}):
        with pytest.raises(SystemExit):
            build_specs(parse_args(["--count", "1", "--steps", "10", "--member-spec", json.dumps([bad])]),
                        str(tmp_path / "e4"))
    d = tmp_path / "member_350"
    d.mkdir()
    (d / "origin.json").write_text(json.dumps({"nisp_artefacts": "mask"}))
    assert _continue_identity("member_350", str(d), {}, {})["nisp_artefacts"] == "mask"
    (d / "origin.json").write_text(json.dumps({}))
    assert _continue_identity("member_350", str(d), {}, {})["nisp_artefacts"] == "off"

    monkeypatch.setattr(ens_mod, "Model", _Recorder)
    base = tmp_path / "ensemble"
    ens = EnsembleModel(str(base), _models=[])
    ens.train_members("lr", "hr", [MemberTrainSpec(name="member_351", seed=1, target_steps=10, run_steps=10,
                                                   forward_onthefly=True, nisp_artefacts="real")])
    origin = json.loads((base / "member_351" / "origin.json").read_text())
    assert origin["nisp_artefacts"] == "real"
    assert origin["nisp_artefacts_input_version"] == na.INPUT_VERSION
    assert ens._models[0].trained["nisp_artefacts"] == "real"
