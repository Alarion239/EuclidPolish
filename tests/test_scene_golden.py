"""The clean-scene generator gives the same numbers as ever.

A failure here means that the sky, the source catalog or the random draws
changed for an old seed. See tests/golden/make_scene_golden.py for the cases.
"""

from __future__ import annotations

import pytest

from tests.golden.make_scene_golden import CASES, SUITE
from tests.golden.store import Reference


@pytest.fixture(scope="module")
def reference() -> Reference:
    return Reference(SUITE)


@pytest.mark.parametrize("case", CASES)
def test_scene_matches_reference(reference, case):
    differences = reference.differences(case, CASES[case]())
    assert not differences, "\n".join([f"{case} changed:", *differences])


def test_every_case_has_a_reference(reference):
    assert reference.case_names == set(CASES)
