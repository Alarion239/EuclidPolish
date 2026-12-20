"""``scripts/train_ensemble.py`` decides, records and prints what the golden reference holds."""

from __future__ import annotations

import inspect
import json
import re

import pytest

from euclid_polish.model import Model
from euclid_polish.training.recipe import train_keyword
from euclid_polish.training.run_setup import SETTING_NAMES, TrainSettings
from euclid_polish.training.trainer import Trainer
from tests.golden.make_member_training_golden import CASES, REFERENCE, run_case
from tests.golden.retired import without_retired

GOLDEN = json.loads(REFERENCE.read_text(encoding="utf-8"))


def _effective(call: dict) -> dict:
    """A recorded call with the defaults of the real methods filled in: what the training receives."""
    def optional(method):
        return {name: item.default for name, item in inspect.signature(method).parameters.items()
                if item.default is not inspect.Parameter.empty}

    call = {**call, "train": without_retired(call["train"] | {"asinh_knees": call["model"].get("asinh_knees")})}
    del call["train"]["asinh_knees"]
    settings = {train_keyword(name): getattr(TrainSettings, name) for name in SETTING_NAMES}
    defaults = {"model": optional(Model.__init__), "train": {**optional(Trainer.train), **settings}}
    filled = {name: json.dumps({**values, **call[name]}, default=str) for name, values in defaults.items()}
    # The folder of the copied records has a random name.
    return {"member": call["member"],
            **{name: json.loads(re.sub(r"euclid_records_\w+", "euclid_records", text))
               for name, text in filled.items()}}


@pytest.mark.parametrize("name", CASES)
def test_a_run_is_unchanged(name):
    expected, found = GOLDEN["cases"][name], run_case(CASES[name])
    assert found["stdout"] == [line for line in expected["stdout"] if "keeping recorded knee_loss" not in line]
    assert found["specs"] == [without_retired(spec) for spec in expected["specs"]]
    assert found["exit"] == expected["exit"]
    # The order of the keys is part of the file format.
    assert json.dumps(found["origins"]) == json.dumps(expected["origins"])
    assert [_effective(call) for call in found["calls"]] == [_effective(call) for call in expected["calls"]]
