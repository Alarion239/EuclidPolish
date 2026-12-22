"""Record what a run that names no PSF warp and no blackout does with today's defaults.

The other references were recorded with a warp of up to 20 pixels and a blackout of 0.2, and their cases name
both (:mod:`tests.golden.old_defaults`). Today's defaults are 5 and 0.5, the values that the lab's networks
trained with. This reference holds them where they take effect: in every named recipe, in the ``origin.json``
of a new and of a continued network, and in the command of the console.

Rewrite it with ``python -m tests.golden.make_new_defaults_golden``, and only when a change is intended.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any
from unittest import mock

from euclid_polish.training.recipe import TrainingRecipe
from tests.golden import make_member_training_golden, make_training_commands_golden
from tests.golden.old_defaults import OLD_DEFAULTS

REFERENCE = Path(__file__).with_name("new_defaults.json")
RECIPES = {"defaults": TrainingRecipe, "polish": TrainingRecipe.polish, "small": TrainingRecipe.small,
           "euclid_polish": TrainingRecipe.euclid_polish, "production": TrainingRecipe.production}
#: Command lines of ``scripts/train_ensemble.py``: a new network, and one whose ``origin.json`` lacks both.
RUNS = {"add": ["--mode", "add", "--count", "1", "--steps", "10000", "--base-seed", "7", "--forward-onthefly", "1"],
        "continue": ["--mode", "continue", "--members", "member_31", "--extra-steps", "500", "--base-seed", "7",
                     "--forward-onthefly", "1"]}


def _trained_with(argv: list[str]) -> list[dict[str, Any]]:
    """The two settings that the training of each network of the run receives."""
    with (mock.patch.object(make_member_training_golden, "with_old_flags", lambda flags: flags),
          contextlib.redirect_stdout(io.StringIO())):
        calls = make_member_training_golden.run_case(argv)["calls"]
    return [{name: call["train"][name] for name in OLD_DEFAULTS} for call in calls]


def _command_flags() -> dict[str, str]:
    """The two flags of the console's command for a new network, with an untouched System > Config."""
    with mock.patch.object(make_training_commands_golden, "OLD_DEFAULTS", {}):
        words = make_training_commands_golden.command({"base_seed": "7", "forward_onthefly": "1"})
    flags = ["--" + name.replace("_", "-") for name in OLD_DEFAULTS]
    return {flag: words[words.index(flag) + 1] for flag in flags}


def describe() -> dict[str, Any]:
    """Everything the reference holds."""
    recipes = {name: make().settings() for name, make in RECIPES.items()}
    return {"recipes": {name: {key: values[key] for key in OLD_DEFAULTS} for name, values in recipes.items()},
            "runs": {name: _trained_with(argv) for name, argv in RUNS.items()},
            "console command": _command_flags()}


def main() -> None:
    """Write the reference file."""
    REFERENCE.write_text(json.dumps(describe(), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
