"""Seeded combiner fits reproduce their reference, on every branch of the two fitters.

The fits are bit-identical on one machine. The reference allows for another linear-algebra library.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from tests.golden.make_combiner_golden import CASES, REFERENCE, summary

REFERENCES = json.loads(REFERENCE.read_text(encoding="utf-8"))


def test_every_case_has_a_reference():
    assert set(REFERENCES) == set(CASES)


@pytest.mark.parametrize("name", CASES)
def test_a_seeded_fit_reproduces_its_reference(name):
    found, reference = summary(CASES[name]()), REFERENCES[name]
    assert found["steps"] == reference["steps"]
    for key, expected in reference["values"].items():
        np.testing.assert_allclose(found["values"][key], expected, rtol=2e-3, atol=2e-3, err_msg=key)


def test_the_same_seed_gives_the_same_bits():
    first, second = CASES["stream_joint"](), CASES["stream_joint"]()
    np.testing.assert_array_equal(first.coefficients, second.coefficients)
    np.testing.assert_array_equal(first.centers, second.centers)
