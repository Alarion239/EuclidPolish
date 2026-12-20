"""The rarer branches of the scene generator and of the observation model give the same numbers as ever.

A failure here means that pixels, metadata or random draws changed for an old seed. The cases are in
tests/golden/make_scene_branches_golden.py and tests/golden/make_forward_branches_golden.py.
"""

from __future__ import annotations

import pytest

from tests.golden import make_forward_branches_golden, make_scene_branches_golden
from tests.golden.store import Reference

SUITES = (make_scene_branches_golden, make_forward_branches_golden)
CASES = [(module.SUITE, case) for module in SUITES for case in module.CASES]


@pytest.fixture(scope="module")
def references() -> dict[str, Reference]:
    return {module.SUITE: Reference(module.SUITE) for module in SUITES}


@pytest.mark.parametrize(("suite", "case"), CASES)
def test_case_matches_reference(references, suite, case):
    run = next(module.CASES[case] for module in SUITES if module.SUITE == suite)
    differences = references[suite].differences(case, run())
    assert not differences, "\n".join([f"{case} changed:", *differences])


@pytest.mark.parametrize("module", SUITES, ids=lambda module: module.SUITE)
def test_every_case_has_a_reference(references, module):
    assert references[module.SUITE].case_names == set(module.CASES)
