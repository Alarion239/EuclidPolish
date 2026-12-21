"""The cluster side of the console: addresses, job scripts, answers and the commands sent to the cluster."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from euclid_polish.training.kinds import RETIRED
from euclid_polish_lab.web.steps.registry import REGISTRY as STEPS
from euclid_polish_lab.web.steps.training_settings import SETTING_PARAMS
from tests.golden.make_cluster_golden import REFERENCE, describe

#: Refusals whose words are now those of the training program, with the recorded ones.
WORDS = {
    "ValueError: per-member spec must be a JSON list of objects, one per member":
        "ValueError: --member-spec must be a JSON LIST of objects (one per member)",
    "per-member spec must be a JSON list of objects, one per member":
        "--member-spec must be a JSON LIST of objects (one per member)",
    "ValueError: asinh_knees must be positive electrons":
        "TaskParamError: asinh_knees needs at least two distinct positive knees, got [-1.0]",
    "ValueError: milestones must be comma-separated whole steps":
        "TaskParamError: milestones must be a number, got 'a'",
}
#: Routes that the recorded console did not have.
NEW_ROUTES = ("GET /ensemble/train/recipes.json",)
#: What a form of the training step holds for a switch that nobody touched.
SWITCHES = {param.name: param.form_value(param.default) for param in SETTING_PARAMS if param.type == "bool"}


def _of_today(value: Any) -> Any:
    """The reference with the refusals of today, without the settings that are gone."""
    if isinstance(value, dict):
        if "extra_steps" in value:      # the form of a training job
            assert all(value[name] in ("0", "plain") for name in RETIRED.keys() & value.keys())
            value = SWITCHES | {name: entry for name, entry in value.items() if name not in RETIRED}
        return {key: _of_today(entry) for key, entry in value.items()}
    if isinstance(value, list):
        return [_of_today(entry) for entry in value]
    return WORDS.get(value, value) if isinstance(value, str) else value


def _without_training_fields(answers: dict[str, Any]) -> dict[str, Any]:
    """The answers without the form fields of the training step, which follow from the recipe."""
    for group in (answers["answers"][part] for part in ("offline", "online")):
        for request, answer in group.items():
            if "/api/fasrc/steps/status" in request:
                for step in answer["json"]["steps"]:
                    if step["step_id"] == "ensemble_train":
                        del step["task_params"]
    return answers


@pytest.fixture
def both(tmp_path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], dict[str, Any]]:
    # The label stands in the job script, whose hash is recorded.
    monkeypatch.setattr(STEPS.get("ensemble_train"), "label", "Train ensemble (N members, distinct seeds)")
    reference = _of_today(json.loads(REFERENCE.read_text(encoding="utf-8")))
    described = describe(tmp_path.resolve(), monkeypatch)
    for route in NEW_ROUTES:
        del described["routes"][route]
    return _without_training_fields(described), _without_training_fields(reference)


def _differences(now: Any, reference: Any, where: str) -> Iterator[str]:
    if isinstance(now, dict) and isinstance(reference, dict):
        for key in [*reference, *(key for key in now if key not in reference)]:
            if key not in now or key not in reference:
                yield f"{where}/{key}: only {'in the reference' if key in reference else 'now'}"
            else:
                yield from _differences(now[key], reference[key], f"{where}/{key}")
    elif isinstance(now, list) and isinstance(reference, list) and len(now) == len(reference):
        for i, pair in enumerate(zip(now, reference, strict=True)):
            yield from _differences(*pair, f"{where}[{i}]")
    elif now != reference:
        yield f"{where}: {now!r} instead of {reference!r}"


def test_the_cluster_side_is_the_recorded_one(both: tuple[dict, dict]) -> None:
    differences = list(_differences(*both, ""))
    assert not differences, "\n".join(line[:600] for line in differences[:15])
