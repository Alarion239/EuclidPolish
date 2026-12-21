"""Galaxy flux scaling (2026-11-28): live training multiplies the clean galaxy
field (never the stars) by s ~ LogUniform(10, 100) on a share of visits, so
bright extended cores beside blank pixels are in the training set."""
from __future__ import annotations

import json

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.psf.psf_library import load_all_band_psf_sets
from euclid_polish.training.forward_onthefly import OnTheFlyForward
from euclid_polish.training.settings import check_setting
from euclid_polish_lab import ensemble as ens_mod
from euclid_polish_lab.ensemble import MemberTrainSpec, train_members
from euclid_polish_lab.training.members import continue_identity
from scripts.train_ensemble import build_specs, parse_args
from tests.test_galaxy_blur import KW, UntrainedModel, _field


def test_validate_and_off_by_default():
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            check_setting("galaxy_flux_scale_prob", bad)
    sets = load_all_band_psf_sets(psf_dir="/nonexistent_dir_for_test")
    off = OnTheFlyForward(sets, **KW)
    field = _field()
    assert off.galaxy_flux_scale_prob == 0.0
    assert off._scale_galaxies(field, np.random.default_rng(0)) is field


def test_scale_is_log_uniform_in_range_and_same_in_every_band():
    sets = load_all_band_psf_sets(psf_dir="/nonexistent_dir_for_test")
    on = OnTheFlyForward(sets, galaxy_flux_scale_prob=1.0, **KW)
    field = _field()
    lo, hi = Config.TRAIN_GALAXY_FLUX_SCALE_RANGE
    rng = np.random.default_rng(5)
    scales = []
    for _ in range(200):
        out = on._scale_galaxies(field, rng)
        ratio = out.sum(axis=(0, 1)) / field.sum(axis=(0, 1))
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-5)       # colours kept
        scales.append(ratio[0])
    scales = np.array(scales)
    assert scales.min() >= lo * (1 - 1e-5) and scales.max() <= hi * (1 + 1e-5)
    assert abs(np.median(np.log(scales)) - 0.5 * np.log(lo * hi)) < 0.25


def test_spec_cli_continue_and_origin(tmp_path, monkeypatch):
    member = {"forward_onthefly": True, "galaxy_flux_scale_prob": 0.05}
    spec = build_specs(parse_args(["--count", "1", "--steps", "10", "--member-spec", json.dumps([member])]),
                       str(tmp_path / "e1"))[0]
    assert spec.galaxy_flux_scale_prob == 0.05
    cli = build_specs(parse_args(["--count", "1", "--steps", "10", "--forward-onthefly", "1",
                                  "--galaxy-flux-scale-prob", "0.1"]), str(tmp_path / "e2"))[0]
    assert cli.galaxy_flux_scale_prob == 0.1
    assert build_specs(parse_args(["--count", "1", "--steps", "10"]),
                       str(tmp_path / "e3"))[0].galaxy_flux_scale_prob == 0.0
    for bad in ({**member, "galaxy_flux_scale_prob": 2}, {"galaxy_flux_scale_prob": 0.5}):
        with pytest.raises(SystemExit):
            build_specs(parse_args(["--count", "1", "--steps", "10", "--member-spec", json.dumps([bad])]),
                        str(tmp_path / "e4"))
    d = tmp_path / "member_340"
    d.mkdir()
    (d / "origin.json").write_text(json.dumps({"galaxy_flux_scale_prob": 0.05}))
    assert continue_identity("member_340", str(d), {}, {})["galaxy_flux_scale_prob"] == 0.05

    monkeypatch.setattr(ens_mod, "Model", UntrainedModel)
    base = tmp_path / "ensemble"
    models = train_members(str(base), "lr", "hr", [MemberTrainSpec(name="member_341", seed=1, target_steps=10, run_steps=10,
                                                   forward_onthefly=True, galaxy_flux_scale_prob=0.05)])
    origin = json.loads((base / "member_341" / "origin.json").read_text())
    assert origin["galaxy_flux_scale_prob"] == 0.05
    assert origin["galaxy_flux_scale_range"] == list(Config.TRAIN_GALAXY_FLUX_SCALE_RANGE)
    assert models[0].trained["galaxy_flux_scale_prob"] == 0.05
