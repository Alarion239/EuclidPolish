"""The figure of a training log: the same panels, lines and labels as in the reference."""

from __future__ import annotations

import json

import matplotlib
import pytest

from tests.golden.make_log_plot_golden import CASES, REFERENCE, run_case

matplotlib.use("Agg")


@pytest.fixture(scope="module")
def reference() -> dict:
    return json.loads(REFERENCE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", list(CASES))
def test_the_figure_matches_the_reference(name: str, reference: dict) -> None:
    assert run_case(name) == reference[name]
