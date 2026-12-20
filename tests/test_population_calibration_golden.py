"""The population calibration of both releases gives the recorded queries, fits, payloads and figures."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.golden.make_population_calibration_golden import REFERENCE, RELEASES, describe, record
from tests.golden.store import environment

#: Relative tolerance of a sum of numbers on a platform that did not write the reference.
_PLATFORM_TOLERANCE = 0.02


@pytest.mark.parametrize("release", RELEASES)
def test_the_calibration_gives_the_recorded_outcome(release, tmp_path):
    document = json.loads(REFERENCE.read_text())
    expected = document["releases"][release]
    folder = Path(os.path.realpath(tmp_path)) / "data"

    found = describe(record(release, folder), folder)

    assert found["queries"] == expected["queries"]
    assert found["summary"].keys() == expected["summary"].keys()
    if document["environment"] == environment():
        assert found["sha256"] == expected["sha256"]
        return
    for name, facts in expected["summary"].items():
        assert found["summary"][name].get("keys") == facts.get("keys"), name
        for quantity in {"numbers", "absolute_sum"} & facts.keys():
            assert found["summary"][name][quantity] == pytest.approx(
                facts[quantity], rel=_PLATFORM_TOLERANCE), f"{name}: {quantity}"
