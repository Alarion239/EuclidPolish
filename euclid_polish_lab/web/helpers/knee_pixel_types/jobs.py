"""The jobs of the pixel-types page: the checked request, then the work."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from euclid_polish.io.tolerant import comma_list
from euclid_polish_lab.web.helpers import knee_attribution_runs as runs
from euclid_polish_lab.web.helpers.knee_pixel_types import reports
from euclid_polish_lab.web.helpers.knee_pixel_types.samples import BANDS, KINDS


def _finished_run(run_id: str) -> dict[str, Any]:
    try:
        record = runs.get_run(run_id)
    except KeyError as error:
        raise ValueError(f"unknown knee-attribution run {run_id!r}") from error
    if record.get("status") == "running":
        raise ValueError(f"run {run_id} is still running")
    if not record.get("models"):
        raise ValueError(f"run {run_id} has no model results")
    return record


def _check_model(record: Mapping[str, Any], spec: str) -> None:
    if spec not in record["models"]:
        raise ValueError(f"{spec} is not in run {record['id']}")


def parse_analyze_request(form: Mapping[str, Any]) -> dict[str, Any]:
    """Arguments of :func:`job_analyze`.

    Parameters
    ----------
    form : mapping
        ``run_id``, a finished run, and ``models``, specs of the run separated by commas
        (default: all of them).

    Raises
    ------
    ValueError
        For an unknown or unfinished run or a model that is not in it.
    """
    run_id = str(form.get("run_id", "") or "").strip()
    record = _finished_run(run_id)
    wanted = comma_list(form.get("models"))
    for spec in wanted:
        _check_model(record, spec)
    return {"run_id": run_id, "models": wanted or list(record["models"])}


def _model_run(text: str, key: str) -> reports.ModelRun:
    run_id, _, spec = text.strip().partition("|")
    if not run_id or not spec:
        raise ValueError(f"{key} must be '<run id>|<model spec>'")
    _check_model(_finished_run(run_id), spec)
    return run_id, spec


def parse_compare_request(form: Mapping[str, Any]) -> dict[str, Any]:
    """Arguments of :func:`job_compare`.

    Parameters
    ----------
    form : mapping
        ``a`` and ``b``, each ``<run id>|<model spec>`` (two models, or one model in two
        runs), and ``tag``, an optional suffix of the folder.

    Raises
    ------
    ValueError
        For an unusable model or tag, and for two runs with different seeds: they sampled
        different pixels, which cannot be paired.
    """
    a = _model_run(str(form.get("a", "") or ""), "a")
    b = _model_run(str(form.get("b", "") or ""), "b")
    if a == b:
        raise ValueError("pick two different models (or one model in two runs)")
    if runs.get_run(a[0])["params"].get("seed") != runs.get_run(b[0])["params"].get("seed"):
        raise ValueError("the two runs used different seeds, so they sampled different pixels")
    tag = str(form.get("tag", "") or "").strip()
    if tag and not reports.is_tag(tag):
        raise ValueError("tag: letters, digits, '.', '_', '#' and '-' only")
    return {"a": a, "b": b, "tag": tag}


class _Steps:
    """Counts the steps of a report as the progress of a job, and stops a cancelled one."""

    def __init__(self, cap: runs.JobProgress, total: int) -> None:
        self.cap = cap
        self.total = total
        self.done = 0

    def __call__(self, label: str) -> None:
        self.cap.check_cancelled()
        self.cap.tick(min(self.done, self.total), self.total, label)
        self.done += 1


def job_analyze(cap: runs.JobProgress, *, run_id: str, models: Sequence[str]) -> dict[str, Any]:
    """Analyze models of a run (about two minutes each): ``{run_id, folders}``."""
    total = max(1, len(models) * len(KINDS) * (1 + len(BANDS)))
    folders = reports.analyze_run(run_id, models, progress=_Steps(cap, total))
    cap.tick(total, total, "done")
    return {"run_id": run_id, "folders": [f"{run_id}/{folder.name}" for folder in folders]}


def job_compare(cap: runs.JobProgress, *, a: reports.ModelRun, b: reports.ModelRun,
                tag: str = "") -> dict[str, Any]:
    """Compare two models: ``{folder}``."""
    folder = reports.compare_models(a, b, tag=tag, progress=_Steps(cap, len(KINDS)))
    cap.tick(len(KINDS), len(KINDS), "done")
    return {"folder": folder.name}
