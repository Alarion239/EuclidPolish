"""``scripts/train_ensemble.py`` decides, records and prints what the golden reference holds."""

from __future__ import annotations

import dataclasses
import inspect
import json
import re

import pytest

from euclid_polish.model import Model
from euclid_polish.training.recipe import MODEL_SETTINGS
from euclid_polish.training.run_setup import TrainSettings
from euclid_polish.training.settings import FACTS
from euclid_polish.training.trainer import Trainer
from tests.golden.added import without_added
from tests.golden.make_member_training_golden import CASES, REFERENCE, run_case
from tests.golden.retired import without_retired

KEPT = "keeping recorded"
GOLDEN = json.loads(REFERENCE.read_text(encoding="utf-8"))


def _effective(call: dict) -> dict:
    """A recorded call with the defaults of the real methods filled in: what the training receives."""
    def optional(method):
        return {name: item.default for name, item in inspect.signature(method).parameters.items()
                if item.default is not inspect.Parameter.empty}

    call = {**call, "train": without_retired(call["train"] | {"asinh_knees": call["model"].get("asinh_knees")})}
    del call["train"]["asinh_knees"]
    settings = {FACTS[item.name].keyword if item.name in FACTS else item.name: item.default
                for item in dataclasses.fields(TrainSettings) if item.name not in MODEL_SETTINGS}
    defaults = {"model": optional(Model.__init__), "train": {**optional(Trainer.train), **settings}}
    filled = {name: {**values, **call[name]} for name, values in defaults.items()}
    for facts in FACTS.values():
        if filled["train"].get(facts.keyword, ...) is None:
            filled["train"][facts.keyword] = facts.stands_for
    filled["train"] = without_added(filled["train"])
    texts = {name: json.dumps(values, default=str) for name, values in filled.items()}
    # The folder of the copied records has a random name.
    return {"member": call["member"],
            **{name: json.loads(re.sub(r"euclid_records_\w+", "euclid_records", text))
               for name, text in texts.items()}}


@pytest.mark.parametrize("name", CASES)
def test_a_run_is_unchanged(name):
    expected, found = GOLDEN["cases"][name], without_added(run_case(CASES[name]))
    lines = [line for line in expected["stdout"] if "keeping recorded knee_loss" not in line]
    # One line per kept setting, in any order among themselves.
    assert [line for line in found["stdout"] if KEPT not in line] == [line for line in lines if KEPT not in line]
    assert sorted(found["stdout"]) == sorted(lines)
    assert [without_added(spec) for spec in found["specs"]] == [without_retired(spec) for spec in expected["specs"]]
    assert found["exit"] == expected["exit"]
    # A file written since the reference was made also says whether its network is one-shot.
    for origin in found["origins"].values():
        assert origin.pop("one_shot") == (origin["op"] == "add")
    # The order of the keys is part of the file format.
    assert json.dumps(found["origins"]) == json.dumps(expected["origins"])
    assert [_effective(call) for call in found["calls"]] == [_effective(call) for call in expected["calls"]]
