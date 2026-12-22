"""What Models › Train shows before a submit (``POST /ensemble/train/preview``): the command for the
recipes, and each model's resolved settings beside the recipe or a past job. Local files only."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from euclid_polish.config import Config
from euclid_polish.training.settings import GROUP_OF, setting_type
from euclid_polish_lab.eval.stored_models import locations
from euclid_polish_lab.observability.job_log import JobLog, JobRecord
from euclid_polish_lab.training import members
from euclid_polish_lab.training.members import continued_run_settings
from euclid_polish_lab.web import fasrc_jobs, job_config
from euclid_polish_lab.web.helpers import population_calibration, training_jobs
from euclid_polish_lab.web.steps.training_settings import recipe_forms
from scripts import train_ensemble
from tests.golden.added import without_added


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "ckpt/wdsr"))
    monkeypatch.setattr(job_config, "CONFIG_PATH", str(tmp_path / "job_config.json"))
    monkeypatch.setattr(fasrc_jobs, "JOBLOG", JobLog(str(tmp_path / "joblog.csv")))
    monkeypatch.setattr(population_calibration, "active_star", lambda: {"test": 1})
    return tmp_path


def _spec_value(name, text):
    """A field's text as the Train page puts it into ``member_spec``."""
    if setting_type(name) is bool:
        return text == "1"
    if setting_type(name) in (int, float):
        return float(text) if "." in text or "e" in text else int(text)
    if name == "isotropy_scales":
        return [[float(part) for part in scale.split(":")] for scale in text.split(",")]
    return [float(part) for part in text.split(",")] if setting_type(name) is tuple else text


def recipe_body(kind, *, tiles="tiles.npy", **more):
    """The body the Train page posts for one new model of ``kind`` with its recipe and the file it asks for."""
    form = recipe_forms()[kind]
    values = form["values"]
    if kind == "EuclidPOLISH":
        values["real_equivariance_tiles"] = tiles
    entry = {**form["fixed"],
             **{name: _spec_value(name, values[name]) for name in form["settings"] if values[name] != ""}}
    run = {name: text for name, text in values.items()
           if GROUP_OF[name] not in ("network", "loss", "penalties") and text != ""}
    return {"mode": "add", "count": "1", "array_max_parallel": "4", "base_seed": "7", **run,
            "member_spec": json.dumps([entry]), **more}


#: The argv of one new model with the recipe of its kind (``--member-spec``'s value at ``@SPEC``), as it
#: was before the preview returned anything more.
RECIPE_ARGV = {
    "POLISH": (
        """python scripts/train_ensemble.py --mode add --count 1 --member-names member_00 --steps 1000000
        --num-res-blocks 32 --loss l1 --isotropy-penalty 0 --real-equivariance 0 --star-prior-file
        logs/pipeline/<job>.star-population.<sha>.json --forward-onthefly 1 --psf-warp-prob 1
        --psf-warp-alpha-max 5 --psf-warp-sigma 3 --saturation-mask-prob 0.5 --nisp-artefacts off
        --blank-pixels dr1_light2 --bright-stars off --star-positions nearest_pixel --test-sources shared
        --crops-per-field 8 --hr-crop-size 256
        --target-psf-fwhm-arcsec 0.066 --galaxy-blur-prob 0 --galaxy-blur-fwhm-max 0.4
        --galaxy-flux-scale-prob 0 --smooth-light-prob 0 --member-spec @SPEC --base-seed 7 --batch-size 4
        --evaluate-every 5000 --lr-peak 0.0005 --lr-final 2e-05 --lr-warmup-steps 2000 --plateau-lr-enabled
        0 --plateau-lr-factor 0.5 --plateau-lr-patience 5000 --plateau-lr-min-delta 0.0
        --plateau-lr-min-delta-rel 0.01 --plateau-lr-cooldown 2000 --plateau-lr-min-lr 1e-06
        --plateau-lr-metric combined_loss --plateau-rollback-min-gap 0.2 --plateau-lr-recovery 1
        --checkpoint-metric full_loss""",
        '[{"num_res_blocks": 32, "icnr": false, "loss": "l1"}]'
    ),
    "EuclidPOLISH": (
        """python scripts/train_ensemble.py --mode add --count 1 --member-names member_00 --steps 4000000
        --num-res-blocks 32 --loss l1 --isotropy-penalty 0 --real-equivariance 0 --xla --bf16
        --star-prior-file logs/pipeline/<job>.star-population.<sha>.json --forward-onthefly 1 --psf-subset 64
        --psf-warp-prob 1 --psf-warp-alpha-max 5 --psf-warp-sigma 3 --saturation-mask-prob 0.5
        --noise-texture-jitter --nisp-artefacts off --blank-pixels dr1 --bright-stars off
        --star-positions nearest_pixel --test-sources shared --crops-per-field 8
        --hr-crop-size 256 --target-psf-fwhm-arcsec 0.066 --galaxy-blur-prob 0.5 --galaxy-blur-fwhm-max 0.4
        --galaxy-flux-scale-prob 0.05 --smooth-light-prob 0.2 --member-spec @SPEC --base-seed 7 --batch-size 4
        --evaluate-every 5000 --lr-peak 0.0005 --lr-final 2e-05 --lr-warmup-steps 2000 --plateau-lr-enabled
        0 --plateau-lr-factor 0.5 --plateau-lr-patience 5000 --plateau-lr-min-delta 0.0
        --plateau-lr-min-delta-rel 0.01 --plateau-lr-cooldown 2000 --plateau-lr-min-lr 1e-06
        --plateau-lr-metric combined_loss --plateau-rollback-min-gap 0.2 --plateau-lr-recovery 1
        --checkpoint-metric full_loss""",
        '[{"learn_output_knee": true, "loss": "l2", "num_res_blocks": 16, "asinh_knees": [0.001, 0.01, 0.1, 1'
        '.0, 10.0, 100.0, 1000.0, 10000.0], "output_knee": 10, "icnr": false, "loss_floor": 1, "isotropy_pena'
        'lty": 0.5, "isotropy_knee": 0.01, "isotropy_scales": [[128.0, 2.0, 3.0, 1.0], [128.0, 3.0, 6.0, 1.0]'
        ', [128.0, 6.0, 12.0, 1.0], [128.0, 12.0, 24.0, 1.0], [128.0, 24.0, 48.0, 1.0], [128.0, 48.0, 64.0, 1'
        '.0]], "isotropy_tolerance": 0.05, "real_equivariance": 0.3, "real_equivariance_tiles": "tiles.npy", '
        '"real_equivariance_batch": 2, "real_equivariance_ramp": [0.223333, 0.446667], "real_equivariance_mas'
        'k": [4.0, 4.0]}]'
    ),
}


@pytest.mark.parametrize("kind", ["POLISH", "EuclidPOLISH"])
def test_the_command_of_a_recipe_is_unchanged(env, kind):
    out = training_jobs.train_command_preview(recipe_body(kind))
    text, spec = RECIPE_ARGV[kind]
    assert without_added(out["command"]) == [spec if word == "@SPEC" else word for word in text.split()]


def record(jobid, names, *, mode="add", **params):
    fasrc_jobs.JOBLOG.record_submission(JobRecord(
        jobid=jobid, step_id="ensemble_train", label="Train", submitted_at=f"2026-09-2{jobid[-1]}T00:00:00Z",
        state="COMPLETED", params_json=json.dumps({"mode": mode, "member_names": ",".join(names), **params})))


def rows(out):
    return {row["setting"]: (row["before"], row["after"]) for row in out["comparison"]["rows"]}


def test_a_recipe_differs_from_the_recipe_by_nothing(env):
    out = training_jobs.train_command_preview(recipe_body("EuclidPOLISH"))
    assert rows(out) == {}              # System > Config owns the warp and the dark cores, with the same defaults
    [model] = out["models"]
    assert model["network"] == "EuclidPOLISH" and model["known"]
    assert model["values"]["loss"] == "l2" and model["values"]["num_res_blocks"] == "16"
    assert model["values"]["steps"] == "4000000"
    # --loss l1 and --num-res-blocks 32 stand in the command and the model says otherwise
    assert {"--loss", "--num-res-blocks", "--isotropy-penalty"} <= set(out["overridden"])
    assert out["unread"] == []


def test_a_recipe_without_its_real_cutouts_is_refused(env):
    with pytest.raises(ValueError, match="needs real_equivariance_tiles"):
        training_jobs.train_command_preview(recipe_body("EuclidPOLISH", tiles=""))


def test_a_change_is_named_against_the_recipe_and_a_config_value_says_so(env):
    job_config.update({"saturation_mask_prob": "0.4"})
    body = recipe_body("POLISH", hr_crop_size="384")
    out = training_jobs.train_command_preview(body)
    # The recipe of POLISH has the warp and the blackout of the original; System > Config gives both.
    assert rows(out) == {"psf_warp_alpha_max": ("20", "5"), "saturation_mask_prob": ("0.2", "0.4"),
                         "hr_crop_size": ("256", "384")}
    by = {row["setting"]: row for row in out["comparison"]["rows"]}
    assert by["saturation_mask_prob"]["config"] and not by["hr_crop_size"]["config"]


def test_compare_to_names_a_past_job_and_leaves_the_command_alone(env):
    body = recipe_body("POLISH")
    record("41", ["member_01"], steps="1000000", saturation_mask_prob="0.2", plateau_lr_enabled="1",
           member_spec=body["member_spec"])
    alone = training_jobs.train_command_preview(body)
    out = training_jobs.train_command_preview({**body, "compare_to": "41"})
    assert out["command"] == alone["command"] and out["params"] == alone["params"]
    assert out["comparison"]["against"] == "job" and out["comparison"]["job"] == "41"
    assert rows(out)["saturation_mask_prob"] == ("0.2", "0.5")
    assert rows(out)["plateau_lr_enabled"] == ("1", "0")
    assert "seed" not in rows(out) and "loss" not in rows(out)


def test_a_continued_model_keeps_its_network_and_says_which_flags_it_does_not_read(env):
    spec = recipe_body("EuclidPOLISH")["member_spec"]
    record("41", ["member_01"], steps="1000000", member_spec=spec)
    out = training_jobs.train_command_preview({"mode": "continue", "members": "member_01", "extra_steps": "5000"})
    [model] = out["models"]
    assert model["known"] and model["values"]["num_res_blocks"] == "16" and model["values"]["loss"] == "l2"
    assert out["comparison"]["against"] == "own"
    assert "--loss" in out["unread"]


def test_a_continued_model_without_a_record_is_unknown(env):
    out = training_jobs.train_command_preview({"mode": "continue", "members": "member_09", "extra_steps": "5000"})
    assert out["models"][0]["known"] is False
    assert out["comparison"]["unknown"] == [0]


def _origin_only(env, name):
    """A model of this machine that the job log has no creating run of, with its own record."""
    fixture = Path(__file__).parent / "fixtures" / "old_runs" / "members" / "member_279" / "origin.json"
    folder = Path(locations.ensemble_dir()) / name
    folder.mkdir(parents=True)
    shutil.copy(fixture, folder / "origin.json")


def test_a_continued_model_without_a_job_is_read_from_its_own_record(env):
    _origin_only(env, "member_09")
    job_config.update({"saturation_mask_prob": "0.2"})
    out = training_jobs.train_command_preview({"mode": "continue", "members": "member_09", "extra_steps": "5000"})
    [model] = out["models"]
    assert model["known"] and model["network"] == "EuclidPOLISH"
    values = model["values"]
    assert values["loss"] == "l2" and values["loss_floor"] == "1" and values["isotropy_penalty"] == "0.5"
    assert values["real_equivariance"] == "0.3" and values["num_res_blocks"] == "16"
    assert out["comparison"]["against"] == "own" and out["comparison"]["unknown"] == []
    # recorded 0.5, System > Config says 0.2, and the training script changes it
    assert rows(out)["saturation_mask_prob"] == ("0.5", "0.2")
    assert "loss" not in rows(out) and "isotropy_penalty" not in rows(out)


def _continue_as_the_script(out, monkeypatch):
    """The specs that ``scripts/train_ensemble.py`` builds from the previewed command."""
    monkeypatch.setattr(members, "checkpoint_exists", lambda folder: True)
    monkeypatch.setattr(members, "checkpoint_step", lambda folder: 900_000)
    args = train_ensemble.parse_args(out["command"][2:])
    return train_ensemble.build_specs(args, locations.ensemble_dir()), args


def test_a_continued_model_with_a_job_and_a_record_is_resolved_as_the_script_does(env, monkeypatch):
    _origin_only(env, "member_09")
    path = Path(locations.ensemble_dir()) / "member_09" / "origin.json"
    origin = json.loads(path.read_text())
    del origin["blank_pixels"]
    path.write_text(json.dumps(origin))
    record("40", ["member_09"], steps="1000000", member_spec=recipe_body("EuclidPOLISH")["member_spec"],
           blank_pixels="dr1_light2", plateau_lr_enabled="1")
    out = training_jobs.train_command_preview({"mode": "continue", "members": "member_09", "extra_steps": "5000",
                                               "forward_onthefly": "1"})
    [spec], args = _continue_as_the_script(out, monkeypatch)
    own = continued_run_settings(Path(locations.ensemble_dir()) / "member_09",
                                 train_ensemble._schedule(args, train_ensemble.named_settings(out["command"][2:])))
    values = out["models"][0]["values"]
    assert spec.blank_pixels == "off" and values["blank_pixels"] == "off"
    assert own["plateau_lr_enabled"] is False and values["plateau_lr_enabled"] == "0"
    assert float(values["saturation_mask_prob"]) == spec.saturation_mask_prob
    assert float(values["isotropy_penalty"]) == spec.isotropy_penalty
    assert "blank_pixels" not in rows(out) and "plateau_lr_enabled" not in rows(out)


def test_a_setting_the_compared_job_did_not_record_is_not_taken_for_todays_default(env):
    body = recipe_body("EuclidPOLISH")
    params = {key: value for key, value in body.items() if key not in ("mode", "blank_pixels", "lr_peak")}
    record("41", ["member_01"], **params)
    out = training_jobs.train_command_preview(body | {"compare_to": "41"})
    assert rows(out)["blank_pixels"] == ("off", "dr1")


def test_a_past_value_that_nothing_tells_is_shown_as_not_recorded(env):
    body = recipe_body("EuclidPOLISH")
    params = {key: value for key, value in body.items() if key not in ("mode", "crops_per_field")}
    record("41", ["member_01"], **params)
    out = training_jobs.train_command_preview(body | {"compare_to": "41"})
    assert rows(out)["crops_per_field"] == (None, "8")


def test_a_continued_model_says_the_step_its_checkpoint_is_at(env, monkeypatch):
    _origin_only(env, "member_09")
    monkeypatch.setattr(members, "checkpoint_exists", lambda folder: True)
    monkeypatch.setattr(members, "checkpoint_step", lambda folder: 380_000)
    out = training_jobs.train_command_preview({"mode": "continue", "members": "member_09", "extra_steps": "5000"})
    assert out["models"][0]["from_step"] == 380_000
