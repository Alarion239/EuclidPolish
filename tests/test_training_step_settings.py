"""The training settings on the form and on the command line of the console's training step."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import pytest

from euclid_polish.config import Config
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish.training.settings import FACTS, GROUP_OF, setting_help, setting_type
from euclid_polish_lab.training.setting_text import member_settings, read_setting, write_setting
from euclid_polish_lab.web.steps import training
from euclid_polish_lab.web.steps.task_params import TaskParamError
from euclid_polish_lab.web.steps.training_settings import (
    CONFIG_SETTINGS,
    FLAG_SETTINGS,
    LIVE_SETTINGS,
    SETTING_PARAMS,
    recipe_forms,
)
from scripts.train_ensemble import parse_args

EUCLID_POLISH = {"asinh_knees": "0.1,1,10,100", "learn_output_knee": "1"}
#: A value of every setting that has none in the recipe of EuclidPOLISH or only its default there.
OTHER = {"noise_texture_jitter": True, "nisp_artefacts": "real", "bright_stars": "on", "galaxy_blur_prob": 0.5,
         "galaxy_blur_fwhm_max": 0.3, "galaxy_flux_scale_prob": 0.25, "smooth_light_prob": 0.2, "icnr": True,
         "evaluate_every": 2500, "milestones": (5000, 10000), "batch_size": 8, "crops_per_field": 16,
         "hr_crop_size": 384, "lr_peak": 1e-4, "plateau_lr_enabled": True, "plateau_lr_min_delta_rel": 0.001,
         "plateau_rollback_min_gap": 2.0, "plateau_lr_recovery": False}


@pytest.fixture(autouse=True)
def names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(training, "next_member_names",
                        lambda _folder, count: [f"member_{900 + i}" for i in range(count)])
    monkeypatch.setattr(training, "submitted_member_names", set)
    monkeypatch.setattr(training.population_calibration, "active_star", lambda: {"fingerprint": "stars"})


def _prepare(form: dict[str, str]) -> dict[str, Any]:
    step = training.EnsembleTrainStep()
    return step.prepare_params(step.fill_task_params({"count": "1", **form}))


def _command(form: dict[str, str]) -> list[str]:
    return training.EnsembleTrainStep().build_command(_prepare(form))


def test_the_form_and_config_have_every_setting_of_the_program():
    flags = vars(parse_args([]))
    assert set(FLAG_SETTINGS) == {name for name in FACTS if name in flags}
    assert [param.name for param in SETTING_PARAMS] == [name for name in FLAG_SETTINGS if name not in CONFIG_SETTINGS]
    assert set(FLAG_SETTINGS) >= CONFIG_SETTINGS
    assert set(LIVE_SETTINGS) == {"psf_subset", "psf_warp_prob", "psf_warp_alpha_max", "psf_warp_sigma",
                                  "saturation_mask_prob", "crops_per_field", "hr_crop_size"}


def test_the_program_reads_what_the_form_gave():
    recipe = TrainingRecipe.euclid_polish(real_equivariance_tiles="data/real/tiles.npy").replace(**OTHER)
    form = {name: write_setting(value) for name, value in recipe.settings().items() if name in FLAG_SETTINGS}
    args = vars(parse_args(_command(form)[1:]))
    for name in FLAG_SETTINGS:
        kind = setting_type(name)
        value = bool(args[name]) if kind is bool else read_setting(name, args[name])
        assert value == recipe.settings()[name], name


def test_a_field_says_what_the_run_uses_without_it():
    fields = {param.name: param.to_dict() for param in SETTING_PARAMS}
    assert fields["psf_subset"] == {"name": "psf_subset", "type": "int", "default": None, "unset": "64",
                                    "group": "observation", "help": setting_help("psf_subset"),
                                    "kept": False, "run_wide": False, "list": False}
    assert fields["galaxy_blur_prob"]["kept"] and fields["asinh_knees"]["list"]
    assert fields["evaluate_every"]["run_wide"] and not fields["batch_size"]["run_wide"]
    assert fields["blank_pixels"]["choices"][-1] == "off"
    assert fields["isotropy_scales"]["unset"] == "64:3:21:1,64:2:3:0.003,128:21:42:1"
    assert fields["steps"]["default"] == Config.DEFAULT_TRAIN_STEPS
    assert fields["icnr"]["default"] is False


@pytest.mark.parametrize(("form", "message"), [
    ({"batch_size": "0"}, "batch_size must be a whole number of at least 1, got 0"),
    ({"batch_size": "four"}, "batch_size must be a number, got 'four'"),
    ({"target_psf_fwhm_arcsec": "9"}, r"target_psf_fwhm_arcsec must be in \[0, "),
    ({"blank_pixels": "dr9"}, "blank_pixels must be one of"),
    ({"milestones": "5000,x"}, "milestones must be a number, got 'x'"),
    ({"loss": "l7"}, "loss must be one of"),
])
def test_a_bad_value_is_refused_in_the_words_of_the_recipe(form: dict[str, str], message: str):
    with pytest.raises(TaskParamError, match=message):
        _prepare(form)


@pytest.mark.parametrize(("form", "message"), [
    ({"lr_peak": "0"}, "lr_peak must be greater than 0"),
    ({"psf_warp_prob": "2"}, r"psf_warp_prob must be in \[0, 1\]"),
    ({"milestones": "700", "evaluate_every": "500"}, "milestones .* are not multiples of evaluate_every=500"),
    ({"galaxy_blur_prob": "0.5"}, "galaxy_blur_prob=0.5 needs the live"),
    ({"isotropy_penalty": "0.5"}, "isotropy_penalty=0.5 needs a learned output knee"),
    ({**EUCLID_POLISH, "isotropy_penalty": "0.5"}, "isotropy_penalty=0.5 needs training images in electrons"),
    ({**EUCLID_POLISH, "loss": "l1"}, "loss='l1' for EuclidPOLISH"),
    ({"asinh_knees": "0.1,1"}, "several input knees .* no longer supported"),
    ({"member_spec": '[{"los": "l2"}]'}, "unknown key"),
    ({"member_spec": '[{"num_res_blocks": 0}]'}, "num_res_blocks must be a whole number of at least 1"),
    ({"member_spec": '[{"asinh_knee": 10, "asinh_knees": [1, 2]}]'}, "not both"),
    ({"member_spec": '[{"loss": "l2"}]', "count": "2", "loss_floor": "1"}, "loss_floor=1.0 needs"),
    ({"mode": "fork"}, "fork_from"),
    ({"member_spec": '[{"seed": "x"}]'}, "seed must be a number, got 'x'"),
    ({"member_spec": '[{"seed": -3}]'}, "seed must be a whole number of at least 0, got -3"),
    ({"mode": "fork", "fork_from": "member_279", "member_spec": '[{"seed": "1.5"}]'}, "seed must be a whole number"),
])
def test_settings_that_do_not_fit_are_refused_before_the_submit(form: dict[str, str], message: str):
    with pytest.raises(ValueError, match=message):
        _command(form)


def test_the_loss_follows_the_network():
    assert _prepare({})["loss"] == "l1"
    assert _prepare({"loss": "l2"})["loss"] == "l2"
    assert _prepare(EUCLID_POLISH)["loss"] == "l2"
    assert "--learn-output-knee" in _command(EUCLID_POLISH)


def test_the_network_of_a_forked_model_is_judged_by_the_program():
    """The form does not know that the source has knees, so it cannot refuse a setting of EuclidPOLISH."""
    spec = json.dumps([{"loss": "l2", "isotropy_penalty": 0.5}])
    assert "--member-spec" in _command({"mode": "fork", "fork_from": "member_279", "member_spec": spec,
                                        "forward_onthefly": "1"})


def test_the_last_run_fills_the_form_with_text_and_numbers():
    params = {"isotropy_scales": "64:3:21,128:21:42:2", "batch_size": "4", "noise_aug": "0", "loss": "l3"}
    row = {"state": "COMPLETED", "params_json": json.dumps(params)}
    assert training.EnsembleTrainStep().last_task_params([row]) == {
        "isotropy_scales": "64:3:21:1,128:21:42:2", "batch_size": 4}


@pytest.mark.parametrize("kind", ["POLISH", "EuclidPOLISH"])
def test_the_form_of_a_model_is_the_recipe_of_the_library(kind: str):
    form = recipe_forms()[kind]
    recipe = (TrainingRecipe.polish() if kind == "POLISH"
              else TrainingRecipe.euclid_polish(real_equivariance_tiles="tiles.npy")).replace(forward_onthefly=True)
    if kind == "EuclidPOLISH":
        assert form["values"]["real_equivariance_tiles"] == ""            # the page asks for it
        form["values"]["real_equivariance_tiles"] = "tiles.npy"
    own = [*form["settings"], *form["fixed"]]
    spec = {name: form["values"][name] for name in form["settings"] if form["values"][name]} | form["fixed"]
    spec |= {name: text == "1" for name, text in spec.items() if setting_type(name) is bool and text in ("0", "1")}
    run = {name: text for name, text in form["values"].items() if text and name not in own and GROUP_OF[name] not in
           ("network", "loss", "penalties")}
    args = parse_args(_command({**run, "member_spec": json.dumps([spec])})[1:])
    settings = member_settings(vars(args), json.loads(args.member_spec)[0])
    expected = recipe.settings()
    assert {name: settings[name] for name in own if name in settings} == {
        name: expected[name] for name in own if name in settings}
    assert (int(args.steps), int(args.evaluate_every), args.forward_onthefly, args.xla) == (
        expected["steps"], expected["evaluate_every"], 1, expected["xla"])


@pytest.mark.parametrize(("kind", "other"), [("POLISH", "EuclidPOLISH"), ("EuclidPOLISH", "POLISH")])
def test_a_network_refuses_the_settings_of_the_other(kind: str, other: str):
    forms = recipe_forms()
    recipe = (TrainingRecipe.polish() if kind == "POLISH"
              else TrainingRecipe.euclid_polish(real_equivariance_tiles="tiles.npy"))
    both = set(forms[kind]["settings"]) & set(forms[other]["settings"])
    assert both == {"num_res_blocks", "icnr"}
    texts = {"loss": "l1", "isotropy_scales": "128:2:3:1", "real_equivariance_ramp": "0.1,0.2",
             "asinh_knees": "1,10", "real_equivariance_mask": "4,4"}
    for name in set(forms[other]["settings"]) - both:
        with pytest.raises(ValueError, match=r".+"):
            recipe.replace(**{name: read_setting(name, texts.get(name, "1"))})


def test_the_step_imports_without_tensorflow():
    code = "import sys, euclid_polish_lab.web.steps.training; sys.exit('tensorflow' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def _without_value(name: str) -> bool:
    """Whether the setting has no flag of its own value: a default of no value, or a switch that is off."""
    default = TrainingRecipe().settings()[name]
    return default in (None, ()) or (default is False and not FACTS[name].flag_takes_number)


def test_a_new_model_names_every_setting_with_its_value():
    command = _command({"forward_onthefly": "1"})
    named = {word[2:].replace("-", "_") for word in command if word.startswith("--")}
    assert named >= {name for name in FLAG_SETTINGS if not _without_value(name)}
    assert vars(parse_args(command[1:]))["evaluate_every"] == TrainingRecipe().schedule.evaluate_every


def test_a_continued_model_leaves_the_settings_of_its_run_to_its_record():
    form = {"mode": "continue", "members": "member_279", "continue_basis": "extra", "extra_steps": "10",
            "forward_onthefly": "1"}
    command = _command(form)
    for name in ("evaluate_every", "plateau_lr_min_delta_rel", "plateau_rollback_min_gap", "plateau_lr_recovery"):
        assert "--" + name.replace("_", "-") not in command, name
    assert "--smooth-light-prob" in command                    # a setting of each model is still written
    changed = _command(form | {"evaluate_every": "500", "plateau_lr_recovery": "0"})
    assert changed[changed.index("--evaluate-every") + 1] == "500"
    assert changed[changed.index("--plateau-lr-recovery") + 1] == "0"
