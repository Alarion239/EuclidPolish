"""``Trainer.train`` prints, logs, saves and decides what the golden references hold.

``trainer.json`` is from before runs kept their last validations in ``last/``. A run still does all of it, except
where this module says otherwise. ``trainer_last.json`` holds the whole outcome with ``last/``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from tests.golden.make_trainer_golden import CASES, LAST_REFERENCE, REFERENCE, run_case

OLD = json.loads(REFERENCE.read_text(encoding="utf-8"))
#: A rollback restores ``last/``, with the count of the saved files. It used to restore the best checkpoint with an
#: older count. So the files after a spike have other numbers, but the same content.
RENUMBERED = {"nan_after_a_checkpoint", "spikes_until_it_gives_up", "two_spikes_halve_the_rate",
              "large_ordinary_gradients_of_the_warmup", "resumes_with_the_peaks_of_the_log"}
#: Where the best checkpoint is not that of the last validation, a rollback goes to another step than it used to:
#: the last healthy validation, instead of the best one with the loss of all steps between.
ROLLS_BACK_LESS_FAR = {"a_spike_keeps_the_loss_to_beat", "a_spike_restarts_the_plateau_guard"}


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> dict[str, list[dict[str, Any]]]:
    """Every case, run once when it is first asked for."""
    class Runs(dict[str, list[dict[str, Any]]]):
        def __missing__(self, name: str) -> list[dict[str, Any]]:
            self[name] = run_case(name, Path(tmp_path_factory.mktemp(name)))
            return self[name]

    return Runs()


def without_last(run: dict[str, Any]) -> dict[str, Any]:
    """The outcome of a run without the folder ``last/``."""
    return {**run, "files": [name for name in run["files"] if not name.startswith("last/")],
            "states": {track: states for track, states in run["states"].items() if track != "last"}}


def without_numbers(run: dict[str, Any]) -> dict[str, Any]:
    """The outcome of a run without the numbers of its checkpoint files, which are the counts of saved files."""
    states = {track: [{name: value for name, value in state.items() if name != "save_counter"}
                      for state in saved.values()] for track, saved in run["states"].items()}
    return {**run, "files": sorted(re.sub(r"ckpt-\d+", "ckpt-N", name) for name in run["files"]), "states": states}


@pytest.mark.parametrize("name", [name for name in OLD if name not in ROLLS_BACK_LESS_FAR])
def test_a_training_run_is_that_of_older_versions(name, runs):
    found, expected = [without_last(run) for run in runs[name]], OLD[name]
    assert (found == expected) is (name not in RENUMBERED)
    if name in RENUMBERED:
        found, expected = ([without_numbers(run) for run in case] for case in (found, expected))
    for run, old in zip(found, expected, strict=True):
        assert run.keys() == old.keys()
        for part, value in old.items():
            assert run[part] == value, part


@pytest.mark.parametrize("name", sorted(ROLLS_BACK_LESS_FAR))
def test_a_spike_costs_only_the_steps_since_the_last_validation(name, runs):
    """These two runs go back to step 15 and 20, and used to go back to their best checkpoint at step 5."""
    spiked, back_to, old_back_to = {"a_spike_keeps_the_loss_to_beat": (20, 15, 5),
                                    "a_spike_restarts_the_plateau_guard": (25, 20, 5)}[name]
    for run, step in ((runs[name][0], back_to), (OLD[name][0], old_back_to)):
        evaluated = [call[1]["step"] for call in run["calls"] if call[0] == "eval"]
        assert evaluated[:spiked // 5] == [*range(5, spiked, 5), step + 5]


@pytest.mark.parametrize("name", CASES)
def test_a_training_run_with_its_last_validations_is_unchanged(name, runs):
    golden = json.loads(LAST_REFERENCE.read_text(encoding="utf-8"))[name]
    for run, expected in zip(runs[name], golden, strict=True):
        assert run.keys() == expected.keys()
        for part, value in expected.items():
            assert run[part] == value, part


def test_the_references_have_no_other_cases():
    assert json.loads(LAST_REFERENCE.read_text(encoding="utf-8")).keys() == CASES.keys()
    assert OLD.keys() <= CASES.keys()
