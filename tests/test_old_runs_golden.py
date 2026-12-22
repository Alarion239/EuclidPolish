"""Old runs keep loading the same way.

The ``origin.json`` files, checkpoint stamps and provenance sidecars of old runs in ``tests/fixtures/old_runs``
must read as the reference ``tests/golden/old_runs.json`` holds: the recipe, the model spec and the network,
what a continued or forked run takes from them, what the console shows, and the ids, parents and staleness that
the provenance API reads.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from tests.golden.added import without_added
from tests.golden.make_old_runs_golden import MEMBERS, REFERENCE, describe
from tests.golden.old_defaults import OLD_DEFAULTS

GOLDEN = json.loads(REFERENCE.read_text(encoding="utf-8"))
PARTS = ("origin", "recipe", "loading", "runs", "console")
#: The values whose key order is part of a format, with every dict below them ("*" stands for any key). The
#: order of other dicts is that of the code that builds them in memory, so a change of it is no failure.
ORDERED = (
    ("origin",),                                                # the copied origin.json
    ("recipe", "origin_of_a_fork"),                             # the origin.json of a fork
    ("loading", "checkpoint stamp"),                            # provenance.json of the checkpoint
    ("runs", "*", "train_ensemble", "value", "origins"),        # the origin.json files the script writes
    ("console", "models row"),                                  # a row of the console's Models table
)
#: The differences that a failure lists, and the characters it shows of each value.
_SHOWN = 10
_WIDTH = 400


@pytest.fixture(scope="module")
def found() -> dict[str, Any]:
    return without_added(describe())


def _is_ordered(path: tuple[str, ...]) -> bool:
    return any(len(pattern) == len(path)
               and all(want in ("*", key) for want, key in zip(pattern, path, strict=True)) for pattern in ORDERED)


def _short(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= _WIDTH else f"{text[:_WIDTH]}..."


def _differences(found: Any, expected: Any, path: tuple[str, ...], ordered: bool = False) -> Iterator[str]:
    """Each place where ``found`` differs from ``expected``, as ``path: what differs``. A value of another JSON
    type differs even when Python finds it equal (``1`` and ``1.0``, ``True`` and ``1``)."""
    where = "/".join(path)
    if isinstance(expected, dict) and isinstance(found, dict):
        ordered = ordered or _is_ordered(path)
        found = without_added(found)
        for key in sorted(expected.keys() - found.keys()):
            yield f"{where}/{key}: missing, expected {_short(expected[key])}"
        for key in sorted(found.keys() - expected.keys()):
            yield f"{where}/{key}: new, found {_short(found[key])}"
        common = [key for key in expected if key in found]
        if ordered and [key for key in found if key in expected] != common:
            yield f"{where}: keys in the order {list(found)}, expected {list(expected)}"
        for key in common:
            yield from _differences(found[key], expected[key], (*path, key), ordered)
    elif isinstance(expected, list) and isinstance(found, list) and len(found) != len(expected):
        # Items that moved would each differ: name the first one only.
        first = next((index for index, (item, want) in enumerate(zip(found, expected, strict=False))
                      if list(_differences(item, want, path, ordered))), min(len(found), len(expected)))
        yield (f"{where}: {len(found)} items, expected {len(expected)}; from item {first}: "
               f"found {_short(found[first:first + 1])}, expected {_short(expected[first:first + 1])}")
    elif isinstance(expected, list) and isinstance(found, list):
        for index, (item, want) in enumerate(zip(found, expected, strict=True)):
            yield from _differences(item, want, (*path, str(index)), ordered)
    elif type(found) is not type(expected) or found != expected:
        yield f"{where}: found {_short(found)}, expected {_short(expected)}"


def _same(found: Any, expected: Any, *path: str) -> None:
    differences = list(_differences(found, expected, path))
    shown = "\n".join(differences[:_SHOWN])
    more = f"\n... and {len(differences) - _SHOWN} more" if len(differences) > _SHOWN else ""
    if differences:
        pytest.fail(f"{len(differences)} differences from {REFERENCE.name}:\n{shown}{more}", pytrace=False)


def _without_changed_defaults(facts: Any) -> Any:
    """``facts`` without the lines of ``euclid-polish info`` on the settings whose default has changed.

    It lists the settings that differ from today's defaults, in aligned columns. The recipe of the same member,
    which is compared as it is, holds the values.
    """
    if "cli info" not in facts:
        return facts
    lines = [" ".join(line.split()) for line in facts["cli info"]["value"].splitlines()]
    return {**facts, "cli info": {"value": [line for line in lines if line.split(" ")[0] not in OLD_DEFAULTS]}}


def test_every_copied_member_has_a_reference():
    assert sorted(GOLDEN["members"]) == list(MEMBERS)


def test_only_a_format_keeps_its_key_order():
    assert _is_ordered(("runs", "fork", "train_ensemble", "value", "origins"))
    assert not _is_ordered(("runs", "fork", "train_ensemble", "value", "specs"))
    reordered = {"b": 1, "a": {"y": 2, "x": 3}}
    assert not list(_differences(reordered, {"a": {"x": 3, "y": 2}, "b": 1}, ("recipe", "from_origin")))
    assert list(_differences(reordered, {"a": {"x": 3, "y": 2}, "b": 1}, ("origin",))) == [
        "origin: keys in the order ['b', 'a'], expected ['a', 'b']",
        "origin/a: keys in the order ['y', 'x'], expected ['x', 'y']"]
    assert list(_differences({"n": 1.0}, {"n": 1}, ("recipe",))) == ["recipe/n: found 1.0, expected 1"]
    assert list(_differences(["a", "c"], ["a", "b", "c"], ("runs",))) == [
        "runs: 2 items, expected 3; from item 1: found ['c'], expected ['b']"]


@pytest.mark.parametrize("part", PARTS)
@pytest.mark.parametrize("member", MEMBERS)
def test_a_member_reads_as_before(found, member, part):
    now, before = (_without_changed_defaults(side["members"][member][part]) for side in (found, GOLDEN))
    _same(now, before, part)


@pytest.mark.parametrize("part", sorted(GOLDEN["provenance"]))
def test_the_provenance_reads_as_before(found, part):
    _same(found["provenance"][part], GOLDEN["provenance"][part], "provenance", part)
