"""The color and star-formation draws of the model versions of archived calibrations, against stored ones."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from tests.golden.make_color_sfr_draws_golden import CASES, REFERENCE, run_case
from tests.golden.store import environment

REFERENCES = json.loads(REFERENCE.read_text())
#: What a draw takes from the catalog rows: the same on every platform.
_PICKED = ("log_sfr", "sfr_valid", "sfr_borrowed", "sfr_rank", "sfr_class", "neighborhood_rows", "pooling")


def ratios(case: dict[str, Any]) -> list[tuple[float, ...]]:
    return [(draw["ratio_y"], draw["ratio_j"], draw["ratio_h"]) for draw in case["draws"]]


def picked(case: dict[str, Any]) -> list[tuple]:
    return [tuple(draw[name] for name in _PICKED) for draw in case["draws"]]


@pytest.mark.parametrize("name", CASES)
def test_the_seeded_draws_are_the_stored_ones(name):
    found, expected = run_case(*CASES[name]), REFERENCES["cases"][name]
    assert found["rng_state_sha256"] == expected["rng_state_sha256"]
    assert picked(found) == picked(expected)
    # The colors of version 2 go through an eigenvector, whose sign another LAPACK may choose differently.
    if CASES[name][0] == 1:
        np.testing.assert_allclose(ratios(found), ratios(expected), rtol=1e-9)
    if REFERENCES["environment"] == environment():
        assert found == expected


def test_the_cases_reach_every_source_of_a_rate():
    pooling = {draw["pooling"] for case in REFERENCES["cases"].values() for draw in case["draws"]}
    assert pooling == {"forest", "forest_class", "global_class_pool", "forest+global_sfr_pool"}
