"""A few real training steps of POLISH and of EuclidPOLISH give the same weights, losses and generator states.

With the machine, CPU count, TensorFlow thread settings and libraries that wrote the reference, the result
must be bit-identical, so that any change of an operation shows. Elsewhere, processors round differently,
TensorFlow splits its sums over another number of threads, and Python rounds differently when numba is off, as
in CI. On the writing machine, numba off moves the EuclidPOLISH weights by up to 4e-4 of their sum of absolute
values (1.8e-3 with two crops per field) and its printed loss by 5e-5; one or eight TensorFlow threads instead
of ten move them by 3e-5 to 7e-5 and 8e-5. Its loss is that sensitive because the stretch at the smallest
knee, 0.001 e-, is steep where a prediction crosses the negative floor. POLISH moves by 2e-7. The tolerances
lie above these and below the effect of most changed settings: a loss floor of 0.9 instead of 1 moves the
EuclidPOLISH weights by 3.6e-2 and its printed loss by 6e-3, a peak learning rate 10% lower by 0.18 and 5e-2,
an equivariance weight 10% lower by 1.3e-2 and 5e-3, an isotropy tolerance of 0.04 instead of 0.05 its printed
penalty by 8%. An isotropy weight 10% lower moves the weights by 1.2e-3 only, which only the bit-identical
comparison sees.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import pytest

from tests.golden.make_train_weights_golden import CASES, REFERENCE, environment, run


@dataclass(frozen=True)
class Tolerance:
    """Relative tolerances of one case on another machine.

    Parameters
    ----------
    weights : float
        Of the sums of a variable and of its change, relative to its sum of absolute values; of the sums of
        squares and of absolute values, relative to themselves.
    printed : float
        Of a printed number, beyond one unit of its last digit.
    """

    weights: float
    printed: float


TOLERANCES = {"polish": Tolerance(weights=1e-4, printed=1e-4),
              "euclid_polish": Tolerance(weights=1e-2, printed=1e-3)}
#: Compared exactly everywhere: they depend only on the number and the order of the draws and steps.
_EXACT = ("stopped_at", "final_step", "next_draws")


def _close(seen: float, expected: float, tolerance: float, scale: float) -> bool:
    return abs(seen - expected) <= tolerance * abs(scale)


def _variable_differences(seen: dict[str, Any], expected: dict[str, Any], tolerance: float) -> list[str]:
    name = expected["name"]
    if (seen["name"], seen["shape"]) != (name, expected["shape"]):
        return [f"variable {seen['name']} {seen['shape']} instead of {name} {expected['shape']}"]
    out = []
    for prefix in ("", "change_"):
        scale = expected[f"{prefix}sum_of_abs"]
        for key, of in ((f"{prefix}sum", scale), (f"{prefix}sum_of_abs", scale),
                        (f"{prefix}sum_of_squares", expected[f"{prefix}sum_of_squares"])):
            if not _close(seen[key], expected[key], tolerance, of):
                out.append(f"{name} {key}: {seen[key]!r} instead of {expected[key]!r}")
    return out


def _printed_differences(seen: dict[str, str], expected: dict[str, str], tolerance: float) -> list[str]:
    if seen.keys() != expected.keys() or (seen["step"], seen["of"]) != (expected["step"], expected["of"]):
        return [f"validation {seen} instead of {expected}"]
    out = []
    for key, text in expected.items():
        exponent = Decimal(text).as_tuple().exponent
        assert isinstance(exponent, int), f"the reference has {key} = {text}, not a finite number"
        unit = 10.0 ** exponent
        if not abs(float(seen[key]) - float(text)) <= unit + tolerance * abs(float(text)):
            out.append(f"step {expected['step']} {key}: {seen[key]} instead of {text}")
    return out


def differences(seen: dict[str, Any], expected: dict[str, Any], tolerance: Tolerance) -> list[str]:
    """What differs between two results of one case, beyond the tolerance."""
    out = [f"{key}: {seen[key]!r} instead of {expected[key]!r}" for key in _EXACT if seen[key] != expected[key]]
    for name, length in (("variables", len(seen["variables"])), ("validations", len(seen["validations"]))):
        if length != len(expected[name]):
            return [*out, f"{length} {name} instead of {len(expected[name])}"]
    for a, b in zip(seen["variables"], expected["variables"], strict=True):
        out += _variable_differences(a, b, tolerance.weights)
    for a, b in zip(seen["validations"], expected["validations"], strict=True):
        out += _printed_differences(a, b, tolerance.printed)
    return out


@pytest.mark.parametrize("case", CASES)
def test_the_weights_after_a_few_steps_are_unchanged(case, tmp_path):
    reference = json.loads(REFERENCE.read_text())
    expected = reference[case]
    seen = json.loads(json.dumps(run(case, tmp_path)))
    if environment() == reference["environment"]:
        assert seen == expected, "\n".join(["not bit-identical to the reference of this machine:",
                                            *differences(seen, expected, Tolerance(0.0, 0.0))])
    else:
        changed = differences(seen, expected, TOLERANCES[case])
        assert not changed, "\n".join(["beyond the tolerance of another machine:", *changed])

