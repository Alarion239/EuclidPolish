"""Old runs keep loading the same way.

The ``origin.json`` files, checkpoint stamps and provenance sidecars of old runs in ``tests/fixtures/old_runs``
must read as the reference ``tests/golden/old_runs.json`` holds: the recipe, the model spec and the network,
what a continued or forked run takes from them, what the console shows, and the ids, parents and staleness that
the provenance API reads.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.golden.make_old_runs_golden import MEMBERS, REFERENCE, describe

GOLDEN = json.loads(REFERENCE.read_text(encoding="utf-8"))
PARTS = ("origin", "recipe", "loading", "runs", "console")


@pytest.fixture(scope="module")
def found() -> dict[str, Any]:
    return describe()


def _same(found: Any, expected: Any) -> None:
    assert found == expected
    # The order of the keys of origin.json and of the console's payloads is part of their format.
    assert json.dumps(found, ensure_ascii=False) == json.dumps(expected, ensure_ascii=False)


def test_every_copied_member_has_a_reference():
    assert sorted(GOLDEN["members"]) == list(MEMBERS)


@pytest.mark.parametrize("part", PARTS)
@pytest.mark.parametrize("member", MEMBERS)
def test_a_member_reads_as_before(found, member, part):
    _same(found["members"][member][part], GOLDEN["members"][member][part])


@pytest.mark.parametrize("part", sorted(GOLDEN["provenance"]))
def test_the_provenance_reads_as_before(found, part):
    _same(found["provenance"][part], GOLDEN["provenance"][part])
