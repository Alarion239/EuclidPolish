"""Smooth extended light (2026-12-07): live training adds a piece of a large
smooth Sersic galaxy to the clean field on a share of visits, so the net
learns that smooth light on large scales is real (285 deletes it)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from euclid_polish import ensemble as ens_mod
from euclid_polish.config import Config
from euclid_polish.ensemble import EnsembleModel, MemberTrainSpec
from euclid_polish.psf.psf_library import load_all_band_psf_sets
from euclid_polish.sky.observation.noise import background_sigma_e
from euclid_polish.training.forward_onthefly import OnTheFlyForward, validate_smooth_light
from euclid_polish.training.members import _continue_identity
from euclid_polish.training.smooth_light import field_colour, smooth_light
from scripts.train_ensemble import build_specs, parse_args
from tests.test_galaxy_blur import KW, _field, _Recorder


def test_validate_and_off_by_default_keeps_the_field_and_rng():
    assert validate_smooth_light(0.2) == 0.2
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            validate_smooth_light(bad)
    sets = load_all_band_psf_sets(psf_dir="/nonexistent_dir_for_test")
    off = OnTheFlyForward(sets, **KW)
    field = _field()
    rng = np.random.default_rng(0)
    assert off.smooth_light_prob == 0.0
    assert off._add_smooth_light(field, rng) is field
    assert rng.random() == np.random.default_rng(0).random()      # no draw when off


def test_component_is_smooth_positive_finite_and_at_the_drawn_level():
    rng = np.random.default_rng(3)
    sig_hr = background_sigma_e(Config.BANDS[0]) / 4.0
    lo, hi = Config.TRAIN_SMOOTH_LIGHT_LEVEL_SIGMA
    for _ in range(300):
        m = smooth_light((510, 510), rng)
        assert m.shape == (510, 510, 4) and m.dtype == np.float32
        assert np.all(np.isfinite(m)) and np.all(m >= 0) and m[255, 255, 0] > 0
        level = m[254:256, 254:256, 0].mean() / sig_hr           # VIS at the field centre
        assert lo * 0.5 <= level <= hi * 2.0
        # colours: NISP e- ratios near the default, every pixel the same colour
        lit = m[..., 0] > 1e-20
        ratio = m[lit][:, 1:] / m[lit][:, :1]
        np.testing.assert_allclose(ratio, np.broadcast_to(ratio[:1], ratio.shape), rtol=1e-3)
        assert np.all(ratio[0] > 0.02) and np.all(ratio[0] < 1.0)


def test_large_radii_are_nearly_flat_and_colour_follows_the_scene():
    rng = np.random.default_rng(1)
    flat = 0
    for _ in range(200):
        m = smooth_light((510, 510), rng)[..., 0]
        flat += m.max() < 3.0 * m.min()
    assert flat > 8                        # many visits see a gentle gradient or pedestal
    field = _field()
    c = field_colour(field)
    assert c is not None and c[0] == 1.0
    assert field_colour(np.zeros((8, 8, 4), np.float32)) is None


def test_hook_adds_the_component_before_observation():
    sets = load_all_band_psf_sets(psf_dir="/nonexistent_dir_for_test")
    on = OnTheFlyForward(sets, smooth_light_prob=1.0, **KW)
    field = _field()
    out = on._add_smooth_light(field, np.random.default_rng(2))
    assert out.shape == field.shape and out.dtype == np.float32
    assert np.all(out >= field) and out.sum() > field.sum()


def test_spec_cli_continue_and_origin(tmp_path, monkeypatch):
    member = {"forward_onthefly": True, "smooth_light_prob": 0.2}
    spec = build_specs(parse_args(["--count", "1", "--steps", "10", "--member-spec", json.dumps([member])]),
                       str(tmp_path / "e1"))[0]
    assert spec.smooth_light_prob == 0.2
    cli = build_specs(parse_args(["--count", "1", "--steps", "10", "--forward-onthefly", "1",
                                  "--smooth-light-prob", "0.1"]), str(tmp_path / "e2"))[0]
    assert cli.smooth_light_prob == 0.1
    assert build_specs(parse_args(["--count", "1", "--steps", "10"]),
                       str(tmp_path / "e3"))[0].smooth_light_prob == 0.0
    for bad in ({**member, "smooth_light_prob": 2}, {"smooth_light_prob": 0.5}):
        with pytest.raises(SystemExit):
            build_specs(parse_args(["--count", "1", "--steps", "10", "--member-spec", json.dumps([bad])]),
                        str(tmp_path / "e4"))
    d = tmp_path / "member_350"
    d.mkdir()
    (d / "origin.json").write_text(json.dumps({"smooth_light_prob": 0.2}))
    assert _continue_identity("member_350", str(d), {}, {})["smooth_light_prob"] == 0.2

    monkeypatch.setattr(ens_mod, "Model", _Recorder)
    base = tmp_path / "ensemble"
    ens = EnsembleModel(str(base), _models=[])
    ens.train_members("lr", "hr", [MemberTrainSpec(name="member_351", seed=1, target_steps=10, run_steps=10,
                                                   forward_onthefly=True, smooth_light_prob=0.2)])
    origin = json.loads((base / "member_351" / "origin.json").read_text())
    assert origin["smooth_light_prob"] == 0.2
    assert origin["smooth_light_re_arcsec"] == list(Config.TRAIN_SMOOTH_LIGHT_RE_ARCSEC)
    assert ens._models[0].trained["smooth_light_prob"] == 0.2
