"""Whole runs of the sky-cutout download against a made-up archive, compared with the recorded ones."""

from __future__ import annotations

import json

import pytest

from tests.golden import make_sky_cutouts_golden as golden


@pytest.mark.parametrize("scenario", golden.SCENARIOS, ids=lambda scenario: scenario.__name__)
def test_runs_leave_the_recorded_output_and_files(scenario, tmp_path):
    reference = json.loads(golden.REFERENCE.read_text(encoding="utf-8"))[scenario.__name__]

    runs = golden.record(scenario, tmp_path)

    assert [run["argv"] for run in runs] == [run["argv"] for run in reference]
    for run, expected in zip(runs, reference, strict=True):
        assert run == expected, run["argv"]
