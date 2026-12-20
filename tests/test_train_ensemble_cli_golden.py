"""The command line of ``scripts/train_ensemble.py``: every flag and what it parses to."""

from __future__ import annotations

import json

import pytest

from tests.golden.make_train_ensemble_cli_golden import COMMAND_LINES, REFERENCE, describe


@pytest.fixture(scope="module")
def both() -> tuple[dict, dict]:
    return describe(), json.loads(REFERENCE.read_text(encoding="utf-8"))


def test_the_flags_and_their_help_are_unchanged(both: tuple[dict, dict]) -> None:
    now, reference = both
    assert now["description"] == reference["description"]
    assert [flag["flags"] for flag in now["flags"]] == [flag["flags"] for flag in reference["flags"]]
    for flag, expected in zip(now["flags"], reference["flags"], strict=True):
        assert flag == expected


@pytest.mark.parametrize("line", COMMAND_LINES)
def test_a_command_line_parses_as_before(line: str, both: tuple[dict, dict]) -> None:
    now, reference = both
    assert now["parsed"][line] == reference["parsed"][line]
