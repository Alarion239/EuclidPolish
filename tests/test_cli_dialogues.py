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

#: Settings that the shown configurations have gained, at the values that change nothing.
GAINED = (", lr_pixels='sum'", ", source_noise='photon'", ", defect_rates='nominal'", ", psf_warp_center='free'",
          ", psf_negative_pixels='clip'", ", smoothing_kernel=None", ", local_background=None")


def _without_gained(line):
    """A line without the settings of :data:`GAINED`. One with another value stays, and the dialogue fails."""
    for setting in GAINED:
        line = line.replace(setting, "") if isinstance(line, str) else line
    return line


def test_the_reference_has_every_dialogue():
    assert list(REFERENCE) == list(golden.CASES)


@pytest.mark.parametrize("name", golden.CASES)
def test_dialogue(name):
    shown = [_without_gained(line) for line in golden.transcript(golden.CASES[name])]
    assert shown == [WHOLE_SKY.get(str(line), line) for line in REFERENCE[name]]
