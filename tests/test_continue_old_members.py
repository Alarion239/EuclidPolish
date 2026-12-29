"""What an old member continues with, for each setting that holds for a whole run.

The ``origin.json`` files in ``tests/fixtures/old_runs`` were written before runs recorded their learning-rate
schedule, their validations, their plateau guard and their execution. These tests pin the values that reading
such a file gives, and the values that ``scripts/train_ensemble.py --mode continue`` trains the member with
when its command line names none of them.
"""

from __future__ import annotations

from typing import Any
from unittest import mock

import pytest

from euclid_polish.training.recipe import TrainingRecipe, recorded_settings
from euclid_polish.training.settings import FACTS, GROUP_OF
from tests.golden import make_member_training_golden
from tests.golden.make_old_runs_golden import MEMBERS, origin_of

#: What a member whose file has no such key continues with.
OLD_RUN_WIDE: dict[str, Any] = {
    "evaluate_every": 1000, "milestones": (), "lr_peak": 5e-4, "lr_final": 2e-5, "lr_warmup_steps": 2000,
    "plateau_lr_enabled": False, "plateau_lr_factor": 0.5, "plateau_lr_patience": 5000,
    "plateau_lr_min_delta": 0.0, "plateau_lr_min_delta_rel": 0.01, "plateau_lr_cooldown": 2000,
    "plateau_lr_min_lr": 1e-6, "plateau_lr_metric": "combined_loss", "plateau_rollback_min_gap": 0.2,
    "plateau_lr_recovery": True, "checkpoint_metric": "psnr", "deterministic": False, "steps_per_call": 25, "device_prefetch": True}


#: What a continued old member uses for each setting that it keeps, that its file lacks and that does something.
#: The files lack the others because they were off. Members 257 and 258 trained with an isotropy tolerance of 0.05,
#: which ``None`` stands for; member_10 trained before the target blur of 0.066" (b1db48f6, 2026-08-14). None had
#: artifacts in its real crops, which is ``None``.
OLD_KEPT: dict[str, Any] = {"isotropy_tolerance": 0.05, "target_psf_fwhm_arcsec": 0.066, "xla": False,
                            "bf16": False, "real_equivariance_artefacts": None}


def continued(member: str, *flags: str) -> dict[str, Any]:
    """What ``scripts/train_ensemble.py`` gives ``Model`` and ``Model.train`` to continue ``member``."""
    origins = {name: origin_of(name) for name in MEMBERS}
    argv = ["--mode", "continue", "--members", member, "--extra-steps", "500", "--forward-onthefly", "1",
            "--base-seed", "7", *flags]
    with mock.patch.dict(make_member_training_golden.ORIGINS, origins, clear=True):
        run = make_member_training_golden.run_case(argv)
    assert run["exit"] == 0, run["stdout"]
    (call,) = run["calls"]
    return call


def _as_read(value: Any) -> Any:
    """A value as JSON holds it: tuples are lists."""
    return list(value) if isinstance(value, tuple) else value


@pytest.mark.parametrize("member", MEMBERS)
def test_an_old_file_reads_with_the_settings_of_its_time(member):
    settings = TrainingRecipe.from_origin(origin_of(member)).settings()
    assert {name: settings[name] for name in OLD_RUN_WIDE} == OLD_RUN_WIDE


@pytest.mark.parametrize("member", MEMBERS)
def test_an_old_member_continues_with_the_settings_of_its_time(member):
    call = continued(member)
    train = {name: call["train"][name] for name in OLD_RUN_WIDE if name != "deterministic"}
    assert train == {name: _as_read(value) for name, value in OLD_RUN_WIDE.items() if name != "deterministic"}
    assert "deterministic" not in call["model"]


def test_the_command_line_of_a_continued_run_decides_what_it_names():
    call = continued("member_279", "--lr-peak", "0.001", "--evaluate-every", "500", "--milestones", "2000")
    assert (call["train"]["lr_peak"], call["train"]["evaluate_every"], call["train"]["milestones"]) == (
        0.001, 500, [2000])


@pytest.mark.parametrize("member", MEMBERS)
def test_a_kept_setting_that_an_old_file_lacks_reads_as_what_the_member_used(member):
    """A file that lacks a kept setting reads as its default, or as what ``None`` stands for. Each such value
    that does something must stay what continuing the member has used: a changed default needs an ``absent``
    literal next to the field, or the continued member would train with the new value."""
    origin = origin_of(member)
    recipe, recorded = TrainingRecipe.from_origin(origin), recorded_settings(origin)
    for name, facts in FACTS.items():
        group = getattr(recipe, GROUP_OF[name])
        if not facts.kept or GROUP_OF[name] == "network" or name in recorded or not group.uses(name):
            continue
        value = group.effective(name)
        assert name in OLD_KEPT, f"{member} lacks {name}, which now reads as {value!r}: give it an absent value"
        assert value == OLD_KEPT[name], f"{member} reads {name}={value!r}, but trained with {OLD_KEPT[name]!r}"
