"""The settings of a whole run: a new run follows today's defaults and records them, an old member keeps its own.

A change of a default must move a new run and nothing that an old member continues with. The member's
``origin.json`` gives the value, or the ``absent`` literal of the setting if the file predates the key.
"""

from __future__ import annotations

import json
from dataclasses import fields
from typing import Any
from unittest import mock

import pytest

from euclid_polish.training.recipe import UNRECORDED, TrainingRecipe, run_wide_settings
from euclid_polish.training.settings import FACTS, GROUP_OF, GROUPS, Recorded, check_setting, setting_default
from tests.golden import make_member_training_golden, make_training_commands_golden
from tests.golden.make_old_runs_golden import MEMBERS, _script_arguments, origin_of
from tests.test_continue_old_members import OLD_RUN_WIDE


def change_default(monkeypatch: pytest.MonkeyPatch, name: str, value: Any) -> None:
    """Make ``value`` the default of the setting ``name`` wherever the code takes a default from."""
    group = GROUPS[GROUP_OF[name]]
    monkeypatch.setattr(group, name, value)                     # setting_default and the flags
    defaults = list(group.__init__.__defaults__ or ())
    defaults[[item.name for item in fields(group)].index(name)] = value
    monkeypatch.setattr(group.__init__, "__defaults__", tuple(defaults))
    groups: list[Any] = list(TrainingRecipe.__init__.__defaults__ or ())
    groups[list(GROUPS).index(GROUP_OF[name])] = group()
    monkeypatch.setattr(TrainingRecipe.__init__, "__defaults__", tuple(groups))


def run(*argv: str, origins: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Run ``scripts/train_ensemble.py`` on members with these files; one member trains."""
    with mock.patch.dict(make_member_training_golden.ORIGINS, origins, clear=True):
        found = make_member_training_golden.run_case([*argv, "--forward-onthefly", "1", "--base-seed", "7"])
    assert found["exit"] == 0, found["stdout"]
    return found


def test_the_settings_of_a_whole_run_are_those_that_older_files_lack():
    assert set(UNRECORDED) == set(OLD_RUN_WIDE)
    assert all(FACTS[name].recorded is Recorded.RUN_WIDE and not FACTS[name].kept for name in UNRECORDED)


@pytest.mark.parametrize("name", UNRECORDED)
def test_each_has_a_literal_absent_value_of_its_type(name):
    absent = FACTS[name].absent
    assert absent is not None
    assert check_setting(name, absent) == absent
    assert type(absent) is type(setting_default(name))
    assert absent == OLD_RUN_WIDE[name]


def test_a_new_file_gives_its_own_values():
    recipe = TrainingRecipe().replace(lr_peak=1e-3, milestones=(2000,), steps_per_call=5)
    found = run_wide_settings(json.loads(json.dumps(recipe.to_origin())))
    assert (found["lr_peak"], found["milestones"], found["steps_per_call"]) == (1e-3, (2000,), 5)


def test_a_changed_default_moves_a_new_run_but_not_an_old_member(monkeypatch):
    change_default(monkeypatch, "lr_peak", 1e-3)
    change_default(monkeypatch, "steps_per_call", 7)
    origins = {"member_257": origin_of("member_257")}

    new = run("--mode", "add", "--count", "1", "--steps", "100", "--member-names", "member_40", origins=origins)
    (call,) = new["calls"]
    assert (call["train"]["lr_peak"], call["train"]["steps_per_call"]) == (1e-3, 7)
    assert (new["origins"]["member_40"]["lr_peak"], new["origins"]["member_40"]["steps_per_call"]) == (1e-3, 7)

    old = run("--mode", "continue", "--members", "member_257", "--extra-steps", "500", origins=origins)
    (call,) = old["calls"]
    assert (call["train"]["lr_peak"], call["train"]["steps_per_call"]) == (5e-4, 25)
    for member in MEMBERS:
        read = TrainingRecipe.from_origin(origin_of(member))
        assert (read.schedule.lr_peak, read.execution.steps_per_call) == (5e-4, 25), member


def test_a_continued_member_keeps_the_settings_its_file_records(monkeypatch):
    change_default(monkeypatch, "lr_peak", 1e-3)
    recorded = TrainingRecipe.euclid_polish(real_equivariance_tiles="tiles.npy").replace(lr_peak=2e-4, evaluate_every=500, steps_per_call=3)
    origins = {"member_50": json.loads(json.dumps(recorded.to_origin()))}
    (call,) = run("--mode", "continue", "--members", "member_50", "--extra-steps", "500",
                  origins=origins)["calls"]
    assert (call["train"]["lr_peak"], call["train"]["evaluate_every"], call["train"]["steps_per_call"]) == (
        2e-4, 500, 3)
    (call,) = run("--mode", "continue", "--members", "member_50", "--extra-steps", "500", "--lr-peak", "5e-5",
                  origins=origins)["calls"]
    assert (call["train"]["lr_peak"], call["train"]["evaluate_every"]) == (5e-5, 500)



def _continue_with_milestones(evaluate_every: int, milestones: str) -> tuple[int, list[dict[str, Any]],
                                                                         BaseException | None]:
    """Continue a member whose file records this spacing of validations, naming only ``--milestones``.

    Returns the exit status, the trainings and the error behind a refusal.
    """
    recorded = TrainingRecipe.euclid_polish(real_equivariance_tiles="tiles.npy").replace(evaluate_every=evaluate_every)
    origins = {"member_50": json.loads(json.dumps(recorded.to_origin()))}
    argv = ["--mode", "continue", "--members", "member_50", "--extra-steps", "500", "--milestones", milestones,
            "--forward-onthefly", "1", "--base-seed", "7"]
    with mock.patch.dict(make_member_training_golden.ORIGINS, origins, clear=True):
        try:
            found = make_member_training_golden.run_case(argv)
        except SystemExit as stop:
            return int(str(stop.code)), [], stop.__cause__
    return found["exit"], found["calls"], None


def test_milestones_of_a_continued_member_fit_the_spacing_of_its_own_run():
    code, calls, _ = _continue_with_milestones(500, "1500")     # no multiple of the default 1000
    assert code == 0
    assert calls[0]["train"]["milestones"] == [1500]


def test_milestones_that_do_not_fit_a_continued_member_end_the_script_before_training():
    code, calls, cause = _continue_with_milestones(2000, "1000")
    assert (code, calls) == (2, [])
    assert isinstance(cause, ValueError) and "evaluate_every=2000" in str(cause)


def _console_continue(form: dict[str, str]) -> tuple[list[str], dict[str, Any]]:
    """The console's command that continues member_50, whose file records ``lr_peak=2e-4``, and what it trains."""
    recorded = TrainingRecipe.euclid_polish(real_equivariance_tiles="tiles.npy").replace(lr_peak=2e-4, plateau_lr_patience=700)
    origins = {"member_50": json.loads(json.dumps(recorded.to_origin()))}
    command = make_training_commands_golden.command(
        {"mode": "continue", "members": "member_50", "continue_basis": "extra", "extra_steps": "500",
         "forward_onthefly": "1", **form})
    with mock.patch.dict(make_member_training_golden.ORIGINS, origins, clear=True):
        found = make_member_training_golden.run_case(_script_arguments(command))
    assert found["exit"] == 0, found["stdout"]
    (call,) = found["calls"]
    return command, call["train"]


def test_a_console_continue_trains_with_the_schedule_that_the_member_records():
    command, train = _console_continue({})
    assert not [word for word in command if word.removeprefix("--").replace("-", "_") in UNRECORDED]
    assert (train["lr_peak"], train["plateau_lr_patience"]) == (2e-4, 700)


def test_a_console_continue_names_what_its_form_gives():
    command, train = _console_continue({"lr_peak": "0.0001", "evaluate_every": "500"})
    assert command[command.index("--lr-peak") + 1] == "0.0001"
    assert (train["lr_peak"], train["evaluate_every"], train["plateau_lr_patience"]) == (1e-4, 500, 700)
