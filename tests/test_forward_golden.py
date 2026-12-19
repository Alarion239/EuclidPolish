"""The observation model and live training give the same numbers as ever.

Old seeds must replay: records are resumed shard by shard, and checkpoints are
compared across runs. A failure here means that the pixels or the random draws
changed. See docs/forward_model.md for the order of the draws, and
tests/golden/make_forward_golden.py for the cases.
"""

from __future__ import annotations

import pytest

from tests.golden.make_forward_golden import CASES, SUITE
from tests.golden.store import Reference


@pytest.fixture(scope="module")
def reference() -> Reference:
    return Reference(SUITE)


@pytest.mark.parametrize("case", CASES)
def test_forward_matches_reference(reference, case):
    differences = reference.differences(case, CASES[case]())
    assert not differences, "\n".join([f"{case} changed:", *differences])


def test_every_case_has_a_reference(reference):
    assert reference.case_names == set(CASES)
