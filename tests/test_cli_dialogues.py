"""The questions, choices, defaults and texts of the interactive menu, dialogue by dialogue."""
from __future__ import annotations

import json

import pytest

from tests.golden import make_cli_dialogues_golden as golden

pytestmark = pytest.mark.tensorflow
REFERENCE = json.loads(golden.REFERENCE.read_text(encoding="utf-8")) if golden.REFERENCE.exists() else {}

#: Lines of the reference that name the limits of one field, and the lines that name those of the whole sky.
WHOLE_SKY = {
    "✗ RA must be between 265.0 and 275.0 degrees, got 400.0": "✗ RA must be between 0 and 360 degrees, got 400.0",
    "✗ Dec must be between 62.0 and +70.0 degrees, got 95.0": "✗ Dec must be between -90 and +90 degrees, got 95.0",
}


def test_the_reference_has_every_dialogue():
    assert list(REFERENCE) == list(golden.CASES)


@pytest.mark.parametrize("name", golden.CASES)
def test_dialogue(name):
    assert golden.transcript(golden.CASES[name]) == [WHOLE_SKY.get(str(line), line) for line in REFERENCE[name]]
