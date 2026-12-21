"""The jobs submitted from this console: every run, and the earlier runs of one step."""

from __future__ import annotations

from typing import Any

from euclid_polish_lab.web import fasrc_jobs
from euclid_polish_lab.web.cluster.states import display_state, is_unresolved, normalize_state
from euclid_polish_lab.web.errors import Refused
from euclid_polish_lab.web.steps.registry import REGISTRY as STEPS


def runs(*, steps: set[str], states: set[str], search: str, offset: int, limit: int) -> dict[str, Any]:
    """One page of the runs, newest first, with the number of runs per step and per state.

    An empty filter keeps every run. ``states`` holds the states a page shows, or ``UNRESOLVED`` for the jobs
    whose outcome is not known; ``search`` looks in the job id, the label and the step.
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
            "rows": found[offset:offset + limit], "facets": facets, "unresolved": unresolved}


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
    return {"ok": True, "step_id": step_id,
            "history": [fasrc_jobs.compact_row(row) for row in fasrc_jobs.JOBLOG.history_for_step(step_id)],
            "match": fasrc_jobs.compact_row(match) if match else None,
            "task_params_json": wanted}
