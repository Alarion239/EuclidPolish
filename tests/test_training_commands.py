"""The command lines of the training step are the recorded ones, up to the order of the flags."""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.golden.added import without_added
from tests.golden.make_training_commands_golden import FORMS, REFERENCE, command

RECORDED: dict[str, Any] = json.loads(REFERENCE.read_text(encoding="utf-8"))


def _options(argv: list[str]) -> dict[str, Any]:
    """The program and every flag with its value; ``True`` for a flag without one."""
    options: dict[str, Any] = {"program": argv[0]}
    flag = ""
    for word in argv[1:]:
        if word.startswith("--"):
            assert word not in options, f"{word} stands twice"
            flag, options[word] = word, True
        else:
            assert options[flag] is True, f"{flag} has two values"
            options[flag] = json.loads(word) if flag == "--member-spec" else word
    return options


def test_every_form_is_recorded():
    assert {name: entry["form"] for name, entry in RECORDED.items()} == FORMS


@pytest.mark.parametrize("name", FORMS)
def test_the_command_of_a_form_is_the_recorded_one(name: str):
    assert _options(without_added(command(FORMS[name]))) == _options(RECORDED[name]["command"])
