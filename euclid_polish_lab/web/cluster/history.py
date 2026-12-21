"""The jobs submitted from this console: every run, and the earlier runs of one step."""

from __future__ import annotations

from typing import Any

from euclid_polish_lab.observability.job_log import settings_unknown
from euclid_polish_lab.web import fasrc_jobs
from euclid_polish_lab.web.cluster import error_tails
from euclid_polish_lab.web.cluster.states import display_state, is_unresolved, normalize_state
from euclid_polish_lab.web.errors import Refused
from euclid_polish_lab.web.helpers import run_summary
from euclid_polish_lab.web.helpers.training_jobs import Summaries
from euclid_polish_lab.web.steps.registry import REGISTRY as STEPS


def runs(*, steps: set[str], states: set[str], search: str, offset: int, limit: int) -> dict[str, Any]:
    """One page of the runs, newest first, with the number of runs per step and per state.

    An empty filter keeps every run. ``states`` holds the states a page shows, or ``UNRESOLVED`` for the jobs
    whose outcome is not known; ``search`` looks in the job id, the label and the step.

    Each row of the page has a ``summary``, ``settings_recorded`` (False for an imported run whose settings
    nothing tells), a ``failure`` sentence (None when it completed or the cause is
    not known), its ``source`` (``console`` or ``cluster``, the last for an imported run) and ``saved_logs``,
    the error logs kept here. ``log_updated_at`` is up to when the job log is known to be complete, and
    ``unknown_end`` how many runs have no known end.
    """
    rows = _rows()
    facets: dict[str, dict[str, int]] = {"steps": {}, "states": {}}
    for row in rows:
        for facet, value in (("steps", row["step_id"] or "(none)"), ("states", row["state_display"])):
            facets[facet][value] = facets[facet].get(value, 0) + 1
    unresolved = sum(map(_is_unresolved, rows))
    found = [row for row in rows
             if (not steps or row["step_id"] in steps)
             and (not states or row["state_display"] in states
                  or ("UNRESOLVED" in states and _is_unresolved(row)))
             and search.lower() in " ".join(
                 str(row.get(key) or "") for key in ("jobid", "label", "step_id")).lower()]
    return {"ok": True, "total": len(found), "offset": offset, "limit": limit,
            "rows": _described(found[offset:offset + limit]), "facets": facets, "unresolved": unresolved,
            "log_updated_at": fasrc_jobs.log_updated_at(), "unknown_end": unresolved}


def _described(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows with what a page says about each."""
    summarize = Summaries()
    return [{**row, "summary": summarize(row), "settings_recorded": not settings_unknown(row["params"]),
             "failure": run_summary.failure_sentence(row, row["state_display"]),
             "source": row["params"].get("_source") or "console",
             "saved_logs": error_tails.saved_paths(row)} for row in rows]


def _rows() -> list[dict[str, Any]]:
    """The rows of the job log without their large parameters, joined with the state in the database."""
    recorded = {str(row.get("jobid")): row for row in fasrc_jobs.DB.list_recent(100_000)}
    rows = []
    for logged in fasrc_jobs.JOBLOG.list_all():
        jobid = str(logged.get("jobid") or "")
        if not jobid:
            continue
        job = recorded.get(jobid) or {}
        db_state = normalize_state(job.get("state"))
        row = fasrc_jobs.compact_row(logged)
        rows.append({**row,
                     "db_state": db_state or None,
                     "state_display": display_state(logged.get("state"), db_state),
                     "step_id": row.get("step_id") or job.get("step_id") or ""})
    return sorted(rows, key=lambda row: str(row.get("submitted_at") or ""), reverse=True)


def _is_unresolved(row: dict[str, Any]) -> bool:
    return is_unresolved(row.get("state"), row.get("db_state"))


def of_step(step_id: str, form: dict[str, str]) -> dict[str, Any]:
    """The runs of one step, newest first, and the newest one with the settings of ``form`` (``match``)."""
    try:
        STEPS.get(step_id)
    except KeyError as exc:
        raise Refused(f"unknown step: {step_id}", 404) from exc
    wanted = fasrc_jobs.task_params_json(form)
    wanted = "" if wanted == "{}" else wanted
    match = fasrc_jobs.JOBLOG.latest_match(step_id, wanted)
    summarize = Summaries()
    rows = [fasrc_jobs.compact_row(row) for row in fasrc_jobs.JOBLOG.history_for_step(step_id)]
    return {"ok": True, "step_id": step_id,
            "history": [{**row, "summary": summarize(row),
                         "settings_recorded": not settings_unknown(row["params"])} for row in rows],
            "match": _as_form(step_id, fasrc_jobs.compact_row(match)) if match else None,
            "task_params_json": wanted}


def _as_form(step_id: str, row: dict[str, Any]) -> dict[str, Any]:
    """A row that fills the resources of a new run: a count the step fixes is today's."""
    step = STEPS.get(step_id)
    fixed = {"req_cpus": step.fixed_cpus, "req_gpus": step.fixed_gpus}
    return {**row, **{key: str(value) for key, value in fixed.items() if value is not None}}
