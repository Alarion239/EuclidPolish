"""The questions, choices, defaults and texts of the interactive menu, dialogue by dialogue."""
from __future__ import annotations

import json

import pytest

from tests.golden import make_cli_dialogues_golden as golden

pytestmark = pytest.mark.tensorflow
REFERENCE = json.loads(golden.REFERENCE.read_text(encoding="utf-8")) if golden.REFERENCE.exists() else {}


def test_the_reference_has_every_dialogue():
    assert list(REFERENCE) == list(golden.CASES)


@pytest.mark.parametrize("name", golden.CASES)
def test_dialogue(name):
    assert golden.transcript(golden.CASES[name]) == REFERENCE[name]
