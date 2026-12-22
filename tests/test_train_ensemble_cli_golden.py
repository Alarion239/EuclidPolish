"""The command line of ``scripts/train_ensemble.py``: every flag and what it parses to."""

from __future__ import annotations

import json

import pytest

from tests.golden.added import without_added
from tests.golden.make_train_ensemble_cli_golden import COMMAND_LINES, REFERENCE, describe
from tests.golden.retired import without_retired

#: Flags whose help names the two networks: ``(action, default, choices)``.
OTHER_FLAGS = {
    "loss": ("_StoreAction", "l1", ["l1", "l2"]),
    "asinh_knees": ("_StoreAction", "", None),
    "output_knee": ("_StoreAction", None, None),
    "learn_output_knee": ("_StoreTrueAction", False, None),
    "loss_floor": ("_StoreAction", None, None),
    "scored_knees": ("_StoreAction", None, ["one_below_floor"]),
    "isotropy_penalty": ("_StoreAction", 0.0, None),
    "real_equivariance": ("_StoreAction", 0.0, None),
    "member_spec": ("_StoreAction", "", None),
    "plateau_lr_enabled": ("_StoreAction", 0, None),
}


@pytest.fixture(scope="module")
def both() -> tuple[dict, dict]:
    return describe(), json.loads(REFERENCE.read_text(encoding="utf-8"))


def test_the_flags_and_their_help_are_unchanged(both: tuple[dict, dict]) -> None:
    """The flags that the reference does not hold are checked below."""
    now, reference = ({flag["name"]: flag for flag in side["flags"]} for side in both)
    assert [name for name in now if name in reference] == list(reference)
    assert {name: now[name] for name in reference} == reference
    assert now.keys() - reference.keys() == OTHER_FLAGS.keys()


@pytest.mark.parametrize(("name", "expected"), OTHER_FLAGS.items())
def test_a_flag_keeps_its_type_and_default(name: str, expected: tuple, both: tuple[dict, dict]) -> None:
    flag, = (flag for flag in both[0]["flags"] if flag["name"] == name)
    assert (flag["action"], flag["default"], flag["choices"]) == expected


@pytest.mark.parametrize("line", COMMAND_LINES)
def test_a_command_line_parses_as_before(line: str, both: tuple[dict, dict]) -> None:
    now, reference = both
    assert without_added(now["parsed"][line]) == without_retired(reference["parsed"][line])
