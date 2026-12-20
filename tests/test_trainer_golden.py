"""``Trainer.train`` prints, logs, saves and decides what the golden reference holds."""

from __future__ import annotations

import json

import pytest

from tests.golden.make_trainer_golden import CASES, REFERENCE, run_case

GOLDEN = json.loads(REFERENCE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", CASES)
def test_a_training_run_is_unchanged(name, tmp_path):
    found = run_case(name, tmp_path)
    assert len(found) == len(GOLDEN[name])
    for run, expected in zip(found, GOLDEN[name], strict=True):
        assert run.keys() == expected.keys()
        for part, value in expected.items():
            assert run[part] == value, part


def test_the_reference_has_no_other_cases():
    assert GOLDEN.keys() == CASES.keys()
