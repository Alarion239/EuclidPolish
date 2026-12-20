"""``Model.train`` prints the same lines and hands the same network, loss, data and settings to the trainer."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from tests.golden.make_model_train_golden import CASES, REFERENCE, run

#: Trainer arguments that the reference does not have. They state what the trainer would assume without them.
BAND_NAMES = ["VIS", "Y_E", "J_E", "H_E"]
KNEES = {"records_l2_one_knee": 10.0}


def _differences(seen: Any, expected: Any, path: str = "") -> list[str]:
    """Where two JSON values differ; numbers compare to the five digits that the reference keeps."""
    if isinstance(expected, dict) and isinstance(seen, dict):
        return [line for key in expected.keys() | seen.keys() for line in
                _differences(seen.get(key, "missing"), expected.get(key, "missing"), f"{path}/{key}")]
    if isinstance(expected, list) and isinstance(seen, list) and len(expected) == len(seen):
        return [line for i, (a, b) in enumerate(zip(seen, expected, strict=True))
                for line in _differences(a, b, f"{path}[{i}]")]
    if isinstance(expected, float) and isinstance(seen, float) and math.isclose(seen, expected, rel_tol=3e-5):
        return []
    return [] if seen == expected else [f"{path}: {seen!r} instead of {expected!r}"]


@pytest.mark.parametrize("case", CASES)
def test_the_hand_over_to_the_trainer_is_unchanged(case, tmp_path):
    expected = json.loads(REFERENCE.read_text())[case]
    trainer = expected["trainer"]
    trainer |= {"asinh_knee": KNEES.get(case), "band_names": BAND_NAMES}
    # What the trainer does not take any more followed from the knees, or was off.
    assert trainer.pop("output_electrons") == bool(trainer["knees"])
    assert (trainer.pop("output_knee"), trainer.pop("brightness")) == (None, None)
    assert _differences(run(case, tmp_path), expected) == []
