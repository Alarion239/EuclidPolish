"""The joint COSMOS and Euclid fit writes the recorded parameters, checks and plot data."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.golden.make_joint_population_fit_golden import REFERENCE, describe, record
from tests.golden.store import environment

#: Relative tolerance of a sum of numbers on a platform that did not write the reference.
_PLATFORM_TOLERANCE = 0.02


def test_the_fit_gives_the_recorded_outcome(tmp_path):
    document = json.loads(REFERENCE.read_text())
    expected = document["fit"]
    folder = Path(os.path.realpath(tmp_path))

    found = describe(record(folder), folder)

    for name in ("method", "warnings", "gates", "outputs"):
        assert found[name] == expected[name]
    if document["environment"] == environment():
        assert found["sha256"] == expected["sha256"]
        return
    for part in ("summary", "diagnostics"):
        assert found[part].keys() == expected[part].keys()
        for name, facts in expected[part].items():
            assert found[part][name].get("keys") == facts.get("keys"), name
            assert found[part][name]["numbers"] == facts["numbers"], name
            if "absolute_sum" in facts:
                assert found[part][name]["absolute_sum"] == pytest.approx(
                    facts["absolute_sum"], rel=_PLATFORM_TOLERANCE), name
