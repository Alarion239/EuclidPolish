"""The two networks, and what happens to the settings, losses and checkpoints that are gone."""

from __future__ import annotations

import json

import pytest

from euclid_polish.inference import load_model
from euclid_polish.model import Model
from euclid_polish.training import kinds
from euclid_polish.training.origin import write_origin
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish.training.run_setup import TrainSettings, resolve_settings
from euclid_polish.training.settings import NetworkSettings
from euclid_polish_lab.ensemble import EnsembleModel
from scripts.train_ensemble import build_specs, parse_args
from tests import _inference_fixtures as fixtures

KNEES = (1.0, 10.0)
EUCLID_POLISH = {"asinh_knees": KNEES, "learn_output_knee": True, "loss": "l2"}
#: Retired setting -> a value that is gone with it.
GONE = {
    "knee_loss": "plain", "loss_knees": [1.0], "knee_tilt": -0.5, "loss_knee_weights": [1.0, 2.0],
    "lupton_loss": True, "isotropy_per_batch": True, "brightness_consistency": True, "noise_aug": 0.5,
    "bootstrap": 0.7, "starless": True,
}


def _specs(tmp_path, *flags, **entry):
    argv = ["--count", "1", "--steps", "10", "--base-seed", "1", *flags, "--member-spec", json.dumps([entry])]
    return build_specs(parse_args(argv), str(tmp_path))[0]


# -- the two kinds -- #

def test_the_kind_follows_from_the_knees():
    assert NetworkSettings().kind == NetworkSettings(asinh_knee=30.0).kind == kinds.POLISH
    assert NetworkSettings(asinh_knees=KNEES, learn_output_knee=True).kind == kinds.EUCLID_POLISH


@pytest.mark.parametrize("network", [{"asinh_knees": KNEES}, {"asinh_knees": KNEES, "output_knee": 10.0}])
def test_several_knees_need_a_learned_output_knee(network):
    with pytest.raises(kinds.RetiredError, match="no learned output knee.*e9d992d4"):
        NetworkSettings(**network)


def test_a_learned_output_knee_starts_at_a_tenth_of_an_electron():
    """Every way to describe the network resolves the knee that is left out to the same value."""
    chosen = TrainingRecipe().replace(**EUCLID_POLISH)
    assert chosen.network.output_knee == 0.1
    assert chosen.to_origin()["learned_output_knee"]["init_e"] == 0.1


@pytest.mark.parametrize(("kind", "asked", "found"), [
    (kinds.POLISH, None, "l1"), (kinds.POLISH, "l1", "l1"), (kinds.POLISH, "l2", "l2"),
    (kinds.EUCLID_POLISH, None, "l2"), (kinds.EUCLID_POLISH, "l2", "l2"),
])
def test_the_loss_follows_from_the_kind(kind, asked, found):
    assert kinds.loss_for(kind, asked) == found


def test_euclid_polish_has_no_absolute_error():
    with pytest.raises(kinds.RetiredError, match="loss='l1' for EuclidPOLISH"):
        TrainingRecipe().replace(**{**EUCLID_POLISH, "loss": "l1"})
    with pytest.raises(ValueError, match="'l1', 'l2'.*'l9'"):
        kinds.loss_for(kinds.POLISH, "l9")


# -- settings that are gone -- #

def test_the_table_of_this_test_is_complete():
    assert set(GONE) == set(kinds.RETIRED)


@pytest.mark.parametrize("name", kinds.RETIRED)
def test_the_last_value_of_a_retired_setting_is_still_read(tmp_path, name):
    last = kinds.RETIRED[name]
    assert TrainingRecipe().replace(**EUCLID_POLISH, **{name: last}) == TrainingRecipe().replace(**EUCLID_POLISH)
    assert TrainingRecipe.from_origin({name: last}) == TrainingRecipe.from_origin({})
    entry = {**EUCLID_POLISH, name: last}
    assert _specs(tmp_path / "a", **entry) == _specs(tmp_path / "b", **EUCLID_POLISH)


@pytest.mark.parametrize("name", kinds.RETIRED)
def test_another_value_names_the_setting_and_the_last_commit(tmp_path, capsys, name):
    words = f"{name}=.* is no longer supported; commit e9d992d4"
    with pytest.raises(kinds.RetiredError, match=words):
        TrainingRecipe().replace(**EUCLID_POLISH, **{name: GONE[name]})
    with pytest.raises(kinds.RetiredError, match=words):
        TrainingRecipe.from_origin({"asinh_knees": KNEES, "learned_output_knee": {"init_e": 0.1},
                                    "knee_loss": "balanced", name: GONE[name]})
    with pytest.raises(SystemExit):
        _specs(tmp_path, **EUCLID_POLISH, **{name: GONE[name]})
    assert name in (said := capsys.readouterr().out) and "e9d992d4" in said


@pytest.mark.parametrize("loss", kinds.RETIRED_LOSSES)
def test_a_retired_loss_names_the_last_commit(tmp_path, capsys, loss):
    with pytest.raises(kinds.RetiredError, match=f"loss='{loss}'.*e9d992d4"):
        TrainingRecipe().replace(loss=loss)
    with pytest.raises(SystemExit):
        _specs(tmp_path, loss=loss)
    assert "e9d992d4" in capsys.readouterr().out


def test_the_flags_of_old_job_scripts_still_parse(tmp_path):
    """The command line of a EuclidPOLISH job, as the console wrote it."""
    entry = {"loss": "l2", "asinh_knees": list(KNEES), "knee_loss": "balanced", "output_knee": 10,
             "learn_output_knee": True, "noise_aug": 0, "bootstrap": 0, "loss_floor": 1.0}
    spec = _specs(tmp_path, "--loss", "l1", "--noise-aug", "0.0", "--starless", "0", "--forward-onthefly", "1",
                  **entry)
    assert (spec.loss, spec.output_knee, spec.loss_floor, spec.forward_onthefly) == ("l2", 10.0, 1.0, True)


@pytest.mark.parametrize("flags", [("--starless", "1"), ("--noise-aug", "0.5"), ("--bootstrap", "0.7"),
                                   ("--knee-loss", "mean"), ("--loss", "l3")])
def test_a_retired_flag_stops_the_script(capsys, flags):
    with pytest.raises(SystemExit):
        parse_args(["--count", "1", "--steps", "10", *flags])
    assert "e9d992d4" in capsys.readouterr().err


def _recipe_of_an_older_version(**network) -> dict:
    """What ``to_dict`` of a POLISH recipe gave when ``knee_loss`` was a setting, with ``"plain"`` the default."""
    recipe = TrainingRecipe.small().to_dict()
    recipe["network"] |= network
    recipe["loss"] |= {"knee_loss": "plain", "loss_knees": None, "knee_tilt": 0.0, "loss_knee_weights": None,
                       "lupton_loss": False}
    recipe["penalties"] |= {"isotropy_per_batch": False, "brightness_consistency": False}
    recipe["observation"] |= {"noise_aug": 0.0}
    recipe["scene"] |= {"bootstrap": None, "starless": False}
    return recipe


def test_the_plain_mean_over_one_knee_is_no_setting(tmp_path):
    """It was the default of every network, and did nothing with one knee."""
    assert TrainingRecipe.from_dict(_recipe_of_an_older_version()) == TrainingRecipe.small()
    assert TrainingRecipe().replace(knee_loss="plain") == TrainingRecipe()
    assert TrainingRecipe.from_origin({"knee_loss": "plain"}) == TrainingRecipe.from_origin({})
    assert (resolve_settings(None, {"knee_loss": "plain"}, network=NetworkSettings(), data=None)
            == resolve_settings(None, {}, network=NetworkSettings(), data=None))
    plain = _specs(tmp_path / "a", "--knee-loss", "plain", knee_loss="plain")
    assert plain == _specs(tmp_path / "b")
    assert _specs(tmp_path / "c", "--knee-loss", "plain", **EUCLID_POLISH, knee_loss="balanced").asinh_knees


def test_the_plain_mean_over_several_knees_is_refused(tmp_path, capsys):
    network = {"asinh_knees": list(KNEES), "learn_output_knee": True}
    with pytest.raises(kinds.RetiredError, match="knee_loss='plain'"):
        TrainingRecipe.from_dict(_recipe_of_an_older_version(**network))
    with pytest.raises(kinds.RetiredError, match="knee_loss='plain'"):
        TrainingRecipe().replace(**EUCLID_POLISH).replace(knee_loss="plain")
    flags = ("--loss", "l2", "--asinh-knees", "1,10", "--learn-output-knee")
    for argv, entry in (((*flags, "--knee-loss", "plain"), {}), (flags, {"knee_loss": "plain"}),
                        (("--knee-loss", "plain"), EUCLID_POLISH)):
        with pytest.raises(SystemExit) as stop:
            _specs(tmp_path, *argv, **entry)
        assert stop.value.code == 2 and "knee_loss='plain'" in capsys.readouterr().out


@pytest.mark.parametrize("mode", [("continue", "--members"), ("fork", "--fork-from")])
def test_the_knees_of_the_checkpoint_decide_about_the_plain_mean(tmp_path, capsys, monkeypatch, mode):
    monkeypatch.setattr("euclid_polish_lab.training.members.checkpoint_step", lambda _folder: 10)
    argv = ["--mode", mode[0], mode[1], "member_01", "--base-seed", "1", "--knee-loss", "plain"]
    folder = tmp_path / "member_01"
    folder.mkdir()
    (folder / "checkpoint").touch()
    write_origin(folder, TrainingRecipe().to_origin())
    assert build_specs(parse_args(argv), str(tmp_path))
    write_origin(folder, TrainingRecipe().replace(**EUCLID_POLISH).to_origin())
    capsys.readouterr()
    with pytest.raises(SystemExit):
        build_specs(parse_args(argv), str(tmp_path))
    assert "knee_loss='plain'" in capsys.readouterr().out


def test_the_settings_of_model_train_hold_no_retired_one():
    assert not {field for field in TrainSettings.__dataclass_fields__ if field in kinds.RETIRED}


# -- checkpoints that are gone -- #

def _gone(folder, case):
    """Save the checkpoint of a network that this version cannot run."""
    network, origin = {
        "one output per knee": ({"nchan_in": 8, "nchan_out": 8}, {"asinh_knees": KNEES}),
        "fixed output knee": ({"nchan_in": 8, "nchan_out": 4, "input_knees": 2},
                              {"asinh_knees": KNEES, "output_knee": 10.0}),
        "starless": ({"nchan_in": 4, "nchan_out": 4}, {"starless": True}),
    }[case]
    fixtures.save_checkpoint(folder, **network)
    (folder / "origin.json").write_text(json.dumps(origin))
    return str(folder)


@pytest.mark.parametrize("case", ["one output per knee", "fixed output knee", "starless"])
def test_a_retired_checkpoint_does_not_load(tmp_path, case):
    folder = _gone(tmp_path / "member_01", case)
    for load in (load_model, Model.load,
                 lambda path: Model(str(tmp_path / "fork"), init_weights_from=path),
                 lambda path: EnsembleModel(str(tmp_path), labels=["member_01"])):
        with pytest.raises(kinds.RetiredError, match="commit e9d992d4"):
            load(folder)


def test_the_models_of_an_ensemble_keep_the_stars(tmp_path):
    assert EnsembleModel(str(tmp_path), starless=False).members == []
    with pytest.raises(kinds.RetiredError, match="starless=True .*commit e9d992d4"):
        EnsembleModel(str(tmp_path), starless=True)


@pytest.mark.parametrize("origin", [{"starless": True}, {"noise_aug": 0.5}, {"loss_norm": "l3"},
                                    {"asinh_knees": KNEES, "knee_loss": "balanced"}, {"asinh_knees": KNEES}])
def test_a_retired_network_is_not_continued_or_forked(tmp_path, monkeypatch, capsys, origin):
    monkeypatch.setattr("euclid_polish_lab.training.members.checkpoint_step", lambda _folder: 10)
    folder = tmp_path / "member_01"
    fixtures.save_checkpoint(folder, nchan_in=4, nchan_out=4)
    (folder / "origin.json").write_text(json.dumps({"target_steps": 10, **origin}))
    for flags in (["--mode", "continue", "--members", "member_01", "--extra-steps", "5"],
                  ["--mode", "fork", "--count", "1", "--steps", "5", "--fork-from", "member_01"]):
        with pytest.raises(SystemExit):
            build_specs(parse_args(flags), str(tmp_path))
        assert "e9d992d4" in capsys.readouterr().out
