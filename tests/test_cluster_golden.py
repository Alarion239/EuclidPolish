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
NEW_ROUTES = ("GET /ensemble/train/recipes.json", "POST /api/fasrc/history/import",
              "GET /api/knee-attribution/<run_id>/samples",)
#: Keys that the history answers have gained, on the answer and on each of its rows.
NEW_HISTORY_KEYS = ("log_updated_at", "unknown_end")
NEW_ROW_KEYS = ("summary", "failure", "source", "saved_logs", "settings_recorded")
#: What each step says on top of the recorded one.
NEW_STEP_KEY = "test_cpus_per_gpu"
#: Fields that a step's form has gained, with the values that leave its job as it was recorded.
NEW_STEP_FIELDS = {
    "extract_euclid_psf": {"recipe": "legacy", "output_dir": None},
    "psf_rotation_pool": {"wings": "as_measured", "keep_negative_pixels": False, "psf_dir": None,
                          "output_dir": None},
    "synthetic_generate": {"blank_pixels": None},
}
#: A route that the gate no longer refuses: offline it serves the kept end of a failed run's error log.
NOW_UNGATED = "GET /api/fasrc/runs/log"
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
                    # The CPU limit per GPU belongs to a step that has the free test partition, and to no other.
                    limit = step.pop(NEW_STEP_KEY, None)
                    assert limit is None or (step["test_partition"] == "gpu_test" and limit > 0)
                    if step["step_id"] == "ensemble_train":
                        del step["task_params"]
    return answers


def _without_new_fields(described: dict[str, Any]) -> dict[str, Any]:
    """The description of today without :data:`NEW_STEP_FIELDS`, which must hold the recorded behavior."""
    for key, script in described["scripts"].items():
        if (step := key.partition(" ")[0]) in NEW_STEP_FIELDS:
            for param in STEPS.get(step).task_params:
                if param.name in NEW_STEP_FIELDS[step] and param.default is not None:
                    assert script["params"].pop(param.name) == param.form_value(param.default)
    for group in (described["answers"][part] for part in ("offline", "online")):
        for request, answer in group.items():
            if "/api/fasrc/steps/status" in request:
                for step in answer["json"]["steps"]:
                    if step["step_id"] in NEW_STEP_FIELDS:
                        expected = NEW_STEP_FIELDS[step["step_id"]]
                        added = step["task_params"][-len(expected):]
                        del step["task_params"][-len(expected):]
                        assert {field["name"]: field["default"] for field in added} == expected
    return described


def _without_history_additions(answers: dict[str, Any]) -> dict[str, Any]:
    """The answers without what the history of runs says on top of the recorded one."""
    for group in (answers["answers"][part] for part in ("offline", "online")):
        for request, answer in group.items():
            body = answer.get("json") if "/history" in request else None
            if isinstance(body, dict):
                for key in NEW_HISTORY_KEYS:
                    body.pop(key, None)
                for row in [*body.get("rows", []), *body.get("history", [])]:
                    for key in NEW_ROW_KEYS:
                        row.pop(key, None)
    return answers


@pytest.fixture
def both(tmp_path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], dict[str, Any]]:
    # The label stands in the job script, whose hash is recorded.
    monkeypatch.setattr(STEPS.get("ensemble_train"), "label", "Train ensemble (N members, distinct seeds)")
    reference = _of_today(json.loads(REFERENCE.read_text(encoding="utf-8")))
    described = describe(tmp_path.resolve(), monkeypatch)
    for route in NEW_ROUTES:
        del described["routes"][route]
    assert reference["routes"][NOW_UNGATED][1] and not described["routes"][NOW_UNGATED][1]
    reference["routes"][NOW_UNGATED] = described["routes"][NOW_UNGATED]
    return (_without_history_additions(_without_training_fields(_without_new_fields(described))),
            _without_history_additions(_without_training_fields(reference)))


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
