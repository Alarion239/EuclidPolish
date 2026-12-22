"""The text forms of the training settings, which the program and the console share."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from euclid_polish.training.kinds import RetiredError
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish.training.settings import check_setting, setting_default, setting_limits, setting_type
from euclid_polish_lab.training.setting_text import (
    check_retired_text,
    member_entries,
    member_settings,
    read_setting,
    write_setting,
)


@pytest.mark.parametrize("recipe", [TrainingRecipe(), TrainingRecipe.polish(),
                                    TrainingRecipe.euclid_polish(real_equivariance_tiles="data/real/tiles.npy")])
def test_a_setting_reads_back_from_its_text(recipe: TrainingRecipe):
    for name, value in recipe.settings().items():
        if setting_type(name) is not bool and value is not None:
            assert read_setting(name, write_setting(value)) == value, name


@pytest.mark.parametrize(("value", "text"), [
    (None, ""), (True, "1"), (False, "0"), (20.0, "20"), (1e-4, "0.0001"), (0.223333, "0.223333"), (64, "64"),
    ((0.001, 1.0, 1e4), "0.001,1,10000"), (((128.0, 2.0, 3.0, 1.0), (64.0, 3.0, 21.0, 0.5)), "128:2:3:1,64:3:21:0.5"),
    ((), ""), ("dr1_light2", "dr1_light2")])
def test_a_value_is_written_short(value, text):
    assert write_setting(value) == text


def test_a_bad_value_is_named():
    with pytest.raises(ValueError, match=r"galaxy_blur_prob must be in \[0, 1\], got 2.0"):
        read_setting("galaxy_blur_prob", "2")
    with pytest.raises(ValueError, match="batch_size must be a number, got 'four'"):
        read_setting("batch_size", "four")
    with pytest.raises(ValueError, match="'batchsize' is not a training setting; did you mean 'batch_size'"):
        read_setting("batchsize", "4")
    assert read_setting("milestones", "2000, 1000") == (1000, 2000)


def test_a_member_spec_is_a_list_of_known_settings():
    assert member_entries(" ") == []
    assert member_entries('[{"loss": "l2", "lupton_loss": false, "bootstrap": 0}, {}]') == [{"loss": "l2"}, {}]
    for text, message in (("[", "not valid JSON"), ("{}", "JSON LIST of objects"), ("[1]", "JSON LIST of objects"),
                          ('[{}, {"los": "l2"}]', r"--member-spec\[1\]: unknown key\(s\) \['los'\]")):
        with pytest.raises(ValueError, match=message):
            member_entries(text)
    with pytest.raises(RetiredError, match="noise_aug=1"):
        member_entries('[{"noise_aug": 1}]')


def test_the_flags_stand_under_the_entry_of_a_member():
    flags = {name: setting_default(name) for name in TrainingRecipe.SETTINGS} | {"loss": "l1", "psf_subset": "0"}
    assert member_settings(flags, {})["loss"] == "l1"
    settings = member_settings(flags, {"loss": "l2", "asinh_knees": [0.1, 10], "learn_output_knee": True})
    assert settings["asinh_knees"] == (0.1, 10.0)
    assert settings["output_knee"] == 0.1
    assert settings["psf_subset"] is None


def test_the_last_value_of_a_setting_that_is_gone_is_accepted():
    for name, text in (("noise_aug", "0"), ("noise_aug", "0.0"), ("knee_loss", "balanced"), ("knee_loss", "plain"),
                       ("starless", "0"), ("bootstrap", "")):
        check_retired_text(name, text)
    check_retired_text("knee_loss", "plain", knees=[10.0])
    for name, text in (("noise_aug", "0.5"), ("knee_loss", "plain"), ("starless", "1")):
        with pytest.raises(RetiredError, match=name):
            check_retired_text(name, text, knees=[0.1, 10.0])


def test_the_module_imports_without_tensorflow():
    code = "import sys, euclid_polish_lab.training.setting_text; sys.exit('tensorflow' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def _accepts(name: str, value: object) -> bool:
    try:
        check_setting(name, value)
    except ValueError:
        return False
    return True


def test_the_limits_for_a_form_are_those_of_the_checks():
    limits = json.loads(json.dumps(setting_limits()))
    assert list(limits) == list(TrainingRecipe.SETTINGS)
    for name, limit in limits.items():
        assert _accepts(name, None) >= limit["optional"], name
        step = 1 if limit["type"] == "int" else 1e-6
        if limit["min"] is not None:
            assert _accepts(name, limit["min"]) is not limit["above_min"], name
            assert _accepts(name, limit["min"] + step) and not _accepts(name, limit["min"] - step), name
        if limit["max"] is not None:
            assert _accepts(name, limit["max"]) and not _accepts(name, limit["max"] + step), name
        for word in limit["choices"] or ():
            assert _accepts(name, word), (name, word)
    assert limits["plateau_lr_factor"] == {"type": "float", "optional": False, "min": 0, "above_min": True, "max": 1,
                                           "choices": None}
    assert limits["plateau_lr_patience"]["min"] == 0 and limits["psf_warp_sigma"]["min"] == 0
    assert limits["loss"]["optional"] and limits["loss"]["choices"] == ["l1", "l2"]
    assert all(limit["min"] is not None for limit in limits.values() if limit["type"] in ("int", "float"))
