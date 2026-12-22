"""train_ensemble.py: CLI args → MemberTrainSpec lists for the three modes."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from euclid_polish.config import Config
from euclid_polish.forward.record_sets import provenance
from euclid_polish.forward.record_sets.provenance import find_noise_model
from euclid_polish_lab.training.members import (
    CHANGED_PREFIX,
    require_current_validation_noise_model,
    require_matching_record_noise_models,
)
from scripts.train_ensemble import _load_json_object_arg, build_specs, parse_args


def _mk_member(base, i):
    d = os.path.join(base, f"member_{i:02d}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "checkpoint"), "w") as f:
        f.write("x")
    return d


def test_frozen_forward_payload_can_be_loaded_from_file(tmp_path):
    payload = {"kind": "stellar_prior", "fingerprint": "a" * 64}
    path = tmp_path / "stars.json"
    path.write_text(json.dumps(payload))

    assert _load_json_object_arg("", str(path), label="stellar prior") == payload
    with pytest.raises(ValueError, match="mutually exclusive"):
        _load_json_object_arg("{}", str(path), label="stellar prior")


def test_generation_snapshot_finds_nested_noise_model():
    assert find_noise_model({"observation": {"noise_model": "model-a"}}) == "model-a"
    assert find_noise_model({"noise_model": "model-b"}) == "model-b"
    assert find_noise_model({"observation": {"add_noise": True}}) is None


def test_a_record_file_names_its_noise_model_through_its_first_stamp(monkeypatch):
    stamp = SimpleNamespace(produced_by="run-1")
    runs = {"run-1": SimpleNamespace(config=SimpleNamespace(fields={"observation": {"noise_model": "model-a"}}))}
    monkeypatch.setattr(provenance.ImageSet, "read",
                        lambda _path, num_images: [SimpleNamespace(prov_stamp=lambda: stamp)] * num_images)
    monkeypatch.setattr(provenance, "default_store", lambda: SimpleNamespace(get_or_none=runs.get))
    assert provenance.record_noise_model("dirty_train") == "model-a"
    stamp.produced_by = "another-run"
    assert provenance.record_noise_model("dirty_train") is None
    stamp.produced_by = None
    assert provenance.record_noise_model("dirty_train") is None


def test_onthefly_requires_validation_with_the_current_noise_model(monkeypatch):
    specs = [type("Spec", (), {"forward_onthefly": True})()]
    monkeypatch.setattr(
        "euclid_polish_lab.training.members._record_noise_model",
        lambda _path: Config.NOISE_MODEL,
    )
    require_current_validation_noise_model(specs, "dirty_validate")

    for recorded in ("an-older-model", None):
        monkeypatch.setattr(
            "euclid_polish_lab.training.members._record_noise_model",
            lambda _path, value=recorded: value,
        )
        with pytest.raises(ValueError, match="regenerate the validation split"):
            require_current_validation_noise_model(specs, "dirty_validate")


def test_record_only_training_skips_the_validation_noise_check(monkeypatch):
    specs = [type("Spec", (), {"forward_onthefly": False})()]

    def unreadable(_path):
        raise AssertionError("record-only runs must not read validation provenance")

    monkeypatch.setattr("euclid_polish_lab.training.members._record_noise_model", unreadable)
    require_current_validation_noise_model(specs, "legacy_validate")


def test_record_training_requires_one_noise_model(monkeypatch):
    specs = [type("Spec", (), {"forward_onthefly": False})()]
    models = {"dirty_train": "model-a", "dirty_validate": "model-b"}
    monkeypatch.setattr(
        "euclid_polish_lab.training.members._record_noise_model",
        lambda path: models[path],
    )
    with pytest.raises(ValueError, match="use different noise models"):
        require_matching_record_noise_models(
            specs, "dirty_train", "dirty_validate",
        )

    models["dirty_validate"] = "model-a"
    require_matching_record_noise_models(specs, "dirty_train", "dirty_validate")

def test_add_mode_uses_passed_names_and_seeds(tmp_path):
    base = str(tmp_path / "ens")
    args = parse_args(["--mode", "add", "--count", "2", "--steps", "1000",
                       "--base-seed", "50",
                       "--member-names", "member_09,member_10"])
    specs = build_specs(args, base)
    assert [(s.name, s.seed, s.target_steps, s.op, s.run_steps)
            for s in specs] == [
        ("member_09", 50, 1000, "add", 1000),
        ("member_10", 51, 1000, "add", 1000)]
    assert all(s.init_from is None for s in specs)


def test_add_mode_allocates_from_disk_when_names_absent(tmp_path):
    base = str(tmp_path / "ens")
    _mk_member(base, 4)
    args = parse_args(["--mode", "add", "--count", "1", "--steps", "10"])
    assert build_specs(args, base)[0].name == "member_05"


def test_add_collision_shifts_past_existing_dir(tmp_path):
    base = str(tmp_path / "ens")
    _mk_member(base, 9)                       # queued twin already created it
    args = parse_args(["--mode", "add", "--count", "1", "--steps", "10",
                       "--member-names", "member_09"])
    assert build_specs(args, base)[0].name == "member_10"


def test_array_add_selects_only_its_positional_member(tmp_path, monkeypatch):
    base = str(tmp_path / "ens")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    args = parse_args(["--mode", "add", "--count", "3", "--steps", "1000",
                       "--base-seed", "50", "--array-task",
                       "--member-names", "member_09,member_10,member_11"])
    (spec,) = build_specs(args, base)
    assert (spec.name, spec.seed) == ("member_10", 51)
    assert not os.path.exists(os.path.join(base, "member_09"))
    assert os.path.isdir(os.path.join(base, "member_10"))


def test_array_add_collision_claims_name_after_sibling_reservations(
        tmp_path, monkeypatch):
    base = str(tmp_path / "ens")
    _mk_member(base, 10)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    args = parse_args(["--mode", "add", "--count", "2", "--steps", "10",
                       "--base-seed", "50",
                       "--array-task",
                       "--member-names", "member_09,member_10"])
    (spec,) = build_specs(args, base)
    assert (spec.name, spec.seed) == ("member_11", 51)
    assert os.path.isdir(os.path.join(base, "member_11"))


def test_array_collision_does_not_claim_a_sibling_target(
        tmp_path, monkeypatch):
    base = str(tmp_path / "ens")
    _mk_member(base, 9)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    args = parse_args(["--mode", "add", "--count", "3", "--steps", "10",
                       "--array-task",
                       "--member-names", "member_09,member_10,member_11"])
    (spec,) = build_specs(args, base)
    assert spec.name == "member_12"
    assert not os.path.exists(os.path.join(base, "member_10"))
    assert not os.path.exists(os.path.join(base, "member_11"))


def test_continue_mode_reads_current_step(tmp_path, monkeypatch):
    base = str(tmp_path / "ens")
    _mk_member(base, 3)
    monkeypatch.setattr("euclid_polish_lab.training.members.checkpoint_step",
                        lambda d: 2000)
    args = parse_args(["--mode", "continue", "--members", "member_03",
                       "--extra-steps", "500"])
    (s,) = build_specs(args, base)
    assert (s.name, s.target_steps, s.run_steps, s.op) == \
        ("member_03", 2500, 500, "continue")
    assert s.init_from is None


def _write_origin(member_dir, **fields):
    with open(os.path.join(member_dir, "origin.json"), "w") as f:
        json.dump(fields, f)


def test_continue_keeps_member_loss_and_target(tmp_path, monkeypatch):
    """Run-wide form defaults must not silently retrain a member as another task."""
    base = str(tmp_path / "ens")
    d = _mk_member(base, 3)
    _write_origin(d, loss_norm="l2", target_psf_fwhm_arcsec=0.0)
    monkeypatch.setattr("euclid_polish_lab.training.members.checkpoint_step",
                        lambda d: 2000)
    args = parse_args(["--mode", "continue", "--members", "member_03",
                       "--extra-steps", "500"])
    (s,) = build_specs(args, base)
    assert s.loss == "l2"
    assert s.target_psf_fwhm_arcsec == 0.0


def test_continue_member_without_origin_takes_the_flags(
    tmp_path, monkeypatch,
):
    base = str(tmp_path / "ens")
    _mk_member(base, 3)
    monkeypatch.setattr("euclid_polish_lab.training.members.checkpoint_step",
                        lambda d: 2000)
    args = parse_args(["--mode", "continue", "--members", "member_03",
                       "--extra-steps", "500"])
    (s,) = build_specs(args, base)
    assert s.loss == "l1"


def test_continue_mode_can_target_one_absolute_step(tmp_path, monkeypatch):
    base = str(tmp_path / "ens")
    _mk_member(base, 3)
    monkeypatch.setattr("euclid_polish_lab.training.members.checkpoint_step",
                        lambda d: 2000)
    args = parse_args(["--mode", "continue", "--members", "member_03",
                       "--target-steps", "5000"])
    (s,) = build_specs(args, base)
    assert (s.name, s.target_steps, s.run_steps, s.op) == \
        ("member_03", 5000, 3000, "continue")


def test_continue_target_skips_member_already_there(tmp_path, monkeypatch):
    base = str(tmp_path / "ens")
    _mk_member(base, 3)
    monkeypatch.setattr("euclid_polish_lab.training.members.checkpoint_step",
                        lambda d: 5000)
    args = parse_args(["--mode", "continue", "--members", "member_03",
                       "--target-steps", "5000"])
    assert build_specs(args, base) == []


def test_array_continue_selects_one_member_and_keeps_original_seed_offset(
        tmp_path, monkeypatch):
    base = str(tmp_path / "ens")
    _mk_member(base, 3)
    _mk_member(base, 5)
    monkeypatch.setattr("euclid_polish_lab.training.members.checkpoint_step", lambda d: 2000)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    args = parse_args(["--mode", "continue",
                       "--members", "member_03,member_05",
                       "--extra-steps", "500", "--base-seed", "20",
                       "--array-task"])
    (spec,) = build_specs(args, base)
    assert (spec.name, spec.seed, spec.target_steps) == ("member_05", 21, 2500)


def test_array_continue_target_uses_selected_members_checkpoint(
        tmp_path, monkeypatch):
    base = str(tmp_path / "ens")
    _mk_member(base, 3)
    _mk_member(base, 5)
    monkeypatch.setattr(
        "euclid_polish_lab.training.members.checkpoint_step",
        lambda d: 2000 if d.endswith("member_03") else 4500,
    )
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    args = parse_args(["--mode", "continue",
                       "--members", "member_03,member_05",
                       "--target-steps", "5000", "--base-seed", "20",
                       "--array-task"])
    (spec,) = build_specs(args, base)
    assert (spec.name, spec.seed, spec.target_steps, spec.run_steps) == \
        ("member_05", 21, 5000, 500)


def test_continue_step_modes_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        parse_args(["--mode", "continue", "--members", "member_03",
                    "--extra-steps", "500", "--target-steps", "5000"])


def test_continue_requires_existing_checkpoint(tmp_path):
    args = parse_args(["--mode", "continue", "--members", "member_08",
                       "--extra-steps", "500"])
    with pytest.raises(SystemExit):
        build_specs(args, str(tmp_path / "ens"))


def test_fork_mode_builds_init_from(tmp_path):
    base = str(tmp_path / "ens")
    d = _mk_member(base, 2)
    lb = os.path.join(d, "loss_best")
    os.makedirs(lb)
    with open(os.path.join(lb, "checkpoint"), "w") as f:
        f.write("x")
    args = parse_args(["--mode", "fork", "--fork-from", "member_02",
                       "--fork-track", "loss", "--count", "2",
                       "--steps", "1000", "--base-seed", "7",
                       "--member-names", "member_09,member_10"])
    specs = build_specs(args, base)
    assert [s.name for s in specs] == ["member_09", "member_10"]
    assert all(s.init_from == os.path.join(base, "member_02", "loss_best")
               for s in specs)
    assert all(s.forked_from == "member_02·loss" for s in specs)
    assert [s.seed for s in specs] == [7, 8]
    assert all(s.op == "fork" for s in specs)


def test_fork_requires_source_checkpoint(tmp_path):
    args = parse_args(["--mode", "fork", "--fork-from", "member_02",
                       "--steps", "10"])
    with pytest.raises(SystemExit):
        build_specs(args, str(tmp_path / "ens"))


def test_required_record_names_drops_dirty_when_all_onthefly(tmp_path):
    from scripts.train_ensemble import required_record_names

    args = parse_args(["--count", "2", "--steps", "10",
                       "--forward-onthefly", "1"])
    specs = build_specs(args, str(tmp_path / "a"))
    names = required_record_names(specs)
    assert "dirty_train" not in names          # skip-dirty generation is fine
    assert {"clean_train", "dirty_validate", "clean_validate"} <= set(names)

    # ONE record-mode member in the batch → dirty_train required again.
    args = parse_args(["--count", "2", "--steps", "10",
                       "--forward-onthefly", "1",
                       "--member-spec", '[{"forward_onthefly": false}]'])
    specs = build_specs(args, str(tmp_path / "b"))
    assert "dirty_train" in required_record_names(specs)


def test_required_record_names_have_the_targets_with_stars(tmp_path):
    from scripts.train_ensemble import required_record_names

    args = parse_args(["--count", "1", "--steps", "10",
                       "--forward-onthefly", "1"])
    names = required_record_names(build_specs(args, str(tmp_path / "a")))
    assert "hr_validate" in names
    assert "hr_train" not in names

    args = parse_args(["--count", "1", "--steps", "10",
                       "--forward-onthefly", "0"])
    names = required_record_names(build_specs(args, str(tmp_path / "b")))
    assert {"hr_validate", "hr_train"} <= set(names)


# -- a continued member: recorded settings plus the changes of the run -- #

#: A member like the production model.
PENALIZED = {
    "seed": 11, "target_steps": 900, "num_res_blocks": 16, "loss_norm": "l2", "forward_onthefly": True,
    "psf_subset": 64, "psf_warp_alpha_max": 5.0, "saturation_mask_prob": 0.5, "batch_size": 4,
    "crops_per_field": 8, "asinh_knees": [0.01, 0.1, 1.0, 10.0], "knee_loss": "balanced", "loss_floor": 1.0,
    "learned_output_knee": {"init_e": 10.0, "min_e": 0.01, "max_e": 1e4}, "isotropy_penalty": 0.5,
    "isotropy_knee": 0.01, "isotropy_scales": [[128, 2, 3, 1]], "isotropy_tolerance": 0.05,
    "real_equivariance": 0.3, "real_equivariance_tiles": "tiles.npy", "real_equivariance_mask": [4, 4]}


@pytest.fixture
def continued(tmp_path, monkeypatch):
    """A function that continues one member with a given ``origin.json``, ``--member-spec`` entry and flags."""
    monkeypatch.setattr("euclid_polish_lab.training.members.checkpoint_step", lambda d: 2000)
    folder = _mk_member(str(tmp_path / "ens"), 3)

    def run(origin, override, *flags):
        _write_origin(folder, **origin)
        args = parse_args(["--mode", "continue", "--members", "member_03", "--extra-steps", "500",
                           "--forward-onthefly", "1", "--member-spec", json.dumps([override]), *flags])
        (spec,) = build_specs(args, str(tmp_path / "ens"))
        return spec
    return run


@pytest.mark.parametrize("override", [
    {"isotropy_knee": 0.1}, {"isotropy_tolerance": 0.0}, {"isotropy_scales": [[64, 3, 21]]},
    {"real_equivariance": 0.1}, {"real_equivariance_ramp": [0.1, 0.2]}, {"real_equivariance_batch": 2},
    {"loss_floor": 0.5}], ids=lambda override: next(iter(override)))
def test_a_partial_override_is_judged_with_the_recorded_settings(continued, override):
    """Alone, each of these needs another setting, which the member has."""
    spec = continued(PENALIZED, override)
    (name, value), = override.items()
    # The entry has lists where the job has tuples, and a scale gets a weight.
    expected = ((64.0, 3.0, 21.0, 1.0),) if name == "isotropy_scales" else value
    found = getattr(spec, name)
    assert (list(found) if isinstance(value, list) else found) == (
        list(expected) if isinstance(value, list) else expected)
    assert spec.isotropy_penalty == 0.5
    assert spec.real_equivariance_tiles == "tiles.npy"


def test_an_override_that_does_not_fit_the_recorded_settings_fails(continued, capsys):
    with pytest.raises(SystemExit) as stop:
        continued(PENALIZED, {"isotropy_scales": [[512, 3, 21]]})
    assert stop.value.code == 2
    assert "isotropy_scales windows [512] must fit the 256-px training crops" in capsys.readouterr().out


def test_turning_a_recorded_setting_off_drops_what_belongs_to_it(continued):
    spec = continued(PENALIZED, {"isotropy_penalty": 0, "real_equivariance": 0.0})
    assert (spec.isotropy_penalty, spec.isotropy_knee, spec.isotropy_scales) == (0.0, None, None)
    assert (spec.real_equivariance, spec.real_equivariance_tiles) == (0.0, None)


def test_a_null_network_setting_does_not_change_the_loss_of_a_continued_member(continued):
    """The member keeps its network with all its knees, whatever the entry says about them."""
    spec = continued(PENALIZED, {"asinh_knees": None})
    assert (spec.loss, spec.loss_floor) == ("l2", 1.0)


def test_a_member_of_a_run_on_data_can_be_continued(continued, capsys):
    """Its record has the schedule too, which the flags of the run set."""
    spec = continued({"loss_norm": "l2", "lr_peak": 1e-3, "evaluate_every": 2, "data": {}}, {})
    assert spec.loss == "l2"
    assert "lr_peak" not in capsys.readouterr().out


def test_a_recorded_live_setting_needs_the_live_forward_model(continued, capsys):
    with pytest.raises(SystemExit):
        continued({"smooth_light_prob": 0.2}, {}, "--forward-onthefly", "0")
    assert "smooth_light_prob=0.2 needs the live" in capsys.readouterr().out


@pytest.mark.parametrize("override", [{}, {"loss": "l2"}])
def test_a_member_trained_with_a_retired_loss_is_not_continued(continued, capsys, override):
    with pytest.raises(SystemExit):
        continued({"loss_norm": "berhu"}, override)
    assert "recorded loss='berhu' is no longer supported" in capsys.readouterr().out


def test_continue_lists_the_recorded_values_it_changes(continued, capsys):
    continued(PENALIZED, {}, "--base-seed", "7", "--psf-warp-alpha-max", "20",
              "--saturation-mask-prob", "0.2", "--batch-size", "16")
    out = capsys.readouterr().out
    changes = [line for line in out.splitlines() if line.startswith(CHANGED_PREFIX)]
    assert sorted(changes) == [f"  ↻ member_03: changing recorded {text}" for text in (
        "batch_size=4 to 16",
        "psf_warp_alpha_max=5.0 to 20.0",
        "saturation_mask_prob=0.5 to 0.2",
        "seed=11 to 7")]


def test_continue_may_change_the_loss_of_polish(continued, capsys):
    assert continued({"asinh_knee": 30.0, "loss_norm": "l2"}, {"loss": "l1"}).loss == "l1"
    assert "member_03: changing recorded loss_norm='l2' to 'l1'" in capsys.readouterr().out


def test_a_setting_without_a_written_flag_gets_one_from_its_field(tmp_path, monkeypatch, capsys):
    """A new setting is such a setting."""
    monkeypatch.setattr("scripts.train_ensemble._add_penalty_flags", lambda _parser: None)
    live = ["--count", "1", "--steps", "10", "--forward-onthefly", "1"]
    (plain,) = build_specs(parse_args(live), str(tmp_path / "a"))
    assert (plain.isotropy_penalty, plain.isotropy_scales) == (0.0, None)
    with pytest.raises(SystemExit):
        parse_args(["--help"])
    assert "on average the error must not prefer a direction" in " ".join(capsys.readouterr().out.split())
    learned = ["--asinh-knees", "1,10", "--learn-output-knee", "--loss", "l2"]
    (changed,) = build_specs(parse_args([*live, *learned, "--isotropy-penalty", "0.5",
                                         "--isotropy-scales", "64:3:21"]), str(tmp_path / "b"))
    assert changed.isotropy_penalty == 0.5
    assert changed.isotropy_scales == ((64.0, 3.0, 21.0, 1.0),)


def test_a_bad_setting_claims_no_member_folder(tmp_path):
    args = parse_args(["--count", "2", "--steps", "10", "--member-spec", json.dumps([{}, {"loss_floor": -1}])])
    with pytest.raises(SystemExit):
        build_specs(args, str(tmp_path / "ens"))
    assert not (tmp_path / "ens").exists()


def test_a_fork_is_judged_by_the_network_of_its_source(tmp_path, capsys):
    base = str(tmp_path / "ens")
    _write_origin(_mk_member(base, 3), **PENALIZED)
    _write_origin(_mk_member(base, 4), asinh_knee=30.0)
    fork = ["--mode", "fork", "--steps", "10", "--forward-onthefly", "1", "--loss", "l2",
            "--isotropy-penalty", "0.5"]
    (spec,) = build_specs(parse_args([*fork, "--fork-from", "member_03"]), base)
    assert (spec.isotropy_penalty, spec.learn_output_knee) == (0.5, False)
    with pytest.raises(SystemExit):
        build_specs(parse_args([*fork, "--fork-from", "member_04"]), base)
    assert "isotropy_penalty=0.5 needs a learned output knee" in capsys.readouterr().out


def test_exact_star_positions_with_another_target_blur_are_refused_before_a_folder(tmp_path, capsys):
    flags = ["--count", "2", "--steps", "10", "--forward-onthefly", "1", "--star-positions", "exact"]
    base = tmp_path / "ensemble"
    with pytest.raises(SystemExit) as stopped:
        build_specs(parse_args([*flags, "--target-psf-fwhm-arcsec", "0.1"]), base)
    assert stopped.value.code == 2
    assert "needs target_fwhm_arcsec=0.066" in capsys.readouterr().out
    assert not base.exists() or not list(base.iterdir())
    assert len(build_specs(parse_args(flags), base)) == 2
