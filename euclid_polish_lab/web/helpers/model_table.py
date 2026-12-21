"""The registered models as table rows, and one model in full.

The training jobs come from the caller: this module reads files only.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.instrument import EUCLID
from euclid_polish.io import tolerant
from euclid_polish.training.inference import infer_checkpoint_num_res_blocks
from euclid_polish.training.kinds import LOSSES, POLISH
from euclid_polish.training.origin import checkpoint_exists
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.ensemble_registry import member_fingerprint
from euclid_polish_lab.eval.knee_psnr import KNEE_GRID_E, integrated_psnr
from euclid_polish_lab.eval.stored_models import locations, model_details, score_store, training_curves

BAND_NAMES = EUCLID.band_names
#: SLURM states of a job that is still going (the model may still grow).
LIVE_JOB_STATES = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING",
                   "REQUEUED", "RESIZING", "SUSPENDED"}
_JOB_KEYS = ("jobid", "state", "submitted_at", "ended_at", "elapsed_seconds", "req_time_limit",
             "gpu_util_mean", "mode")


def jobs_by_member(jobs: Sequence[dict]) -> dict[str, dict]:
    """Model name → the NEWEST training job that created or continued it (``jobs`` newest first)."""
    out: dict[str, dict] = {}
    for job in jobs:
        for name in job["member_names"]:
            out.setdefault(name, job)
    return out


def training_progress(step: int | None, origin: Mapping[str, Any],
                      job: Mapping[str, Any] | None) -> dict[str, Any]:
    """Steps reached vs the target, and whether the training stopped short.

    The target is the continue job's ``target_steps`` when the newest job
    continued the model up to N steps, else ``origin.json``'s. A model whose
    job is still live is ``running``; one below its target once the job ended
    is ``timeout`` (the SLURM time limit, or a crash, stopped it)."""
    target = tolerant.as_int(origin.get("target_steps"))
    if job and job.get("mode") == "continue" and job.get("continue_basis") == "target" \
            and job.get("target_steps"):
        target = int(job["target_steps"])
    if job and (job.get("state") or "") in LIVE_JOB_STATES:
        status = "running"
    elif step is None or not target:
        status = "unknown"
    else:
        status = "complete" if step >= target else "timeout"
    return {"target_steps": target,
            "fraction": (min(1.0, step / target) if step is not None and target else None),
            "status": status, "timeout": status == "timeout"}


def _row(name: str, folder: str, recipe: Mapping[str, Any], job: Mapping[str, Any] | None) -> dict[str, Any]:
    """One model as a row: its recipe (its ``origin.json``), progress, newest job and size."""
    step = model_details.last_step(folder)
    loss_best = os.path.join(folder, "loss_best")
    seed = recipe.get("seed")
    return {
        "name": name, "label": ensemble_registry.member_label(name),
        "starless": bool(recipe.get("starless", False)),
        "regime": _regime(bool(recipe.get("starless"))),
        "origin": recipe or None,
        "op": recipe.get("op"), "forked_from": recipe.get("forked_from"),
        "loss": recipe.get("loss_norm") or LOSSES[POLISH][0],
        "blocks": infer_checkpoint_num_res_blocks(folder),
        "asinh_knee": recipe.get("asinh_knee"),
        "asinh_knees": recipe.get("asinh_knees"),
        "output_knee": recipe.get("output_knee"),
        "learned_output_knee": bool(recipe.get("learned_output_knee")),
        "knee_loss": recipe.get("knee_loss"),
        "noise_aug": recipe.get("noise_aug"), "bootstrap": recipe.get("bootstrap"),
        "icnr": recipe.get("icnr"), "seed": seed if seed is not None else model_details.seed(folder),
        "commit": recipe.get("commit"), "created_at": recipe.get("created_at"),
        "noise_model": recipe.get("noise_model"),
        "step": step, **training_progress(step, recipe, job),
        "job": {key: job[key] for key in _JOB_KEYS} if job else None,
        "has_loss_best": checkpoint_exists(loss_best),
        "size_mb": round(model_details.dir_size_mb(folder), 1),
    }


def _regime(starless: bool) -> str:
    return "starless" if starless else "starfull"


def members_payload(jobs: Sequence[dict] = ()) -> dict[str, Any]:
    """``GET /ensemble/members.json``: one row per ACTIVE member of the
    registry (origin, training job, progress), the names of the registered
    universal models (Models › Universal has their rows) and the archived
    tombstones with their zip location, for restore. A member whose target
    left the stars out cannot run: it is only counted, in
    ``other_regime_members``. ``jobs``: the training jobs, newest first; a
    model without one shows what its files say."""
    base = locations.ensemble_dir()
    registry = ensemble_registry.load_registry(base)
    newest = jobs_by_member(jobs)
    rows = []
    without_stars = 0
    for name in registry["active"]:
        folder = os.path.join(base, name)
        if ensemble_registry.listed_as_starless(folder):
            without_stars += 1
        elif checkpoint_exists(folder):
            recipe, _problem = model_details.listed_origin(folder)
            rows.append(_row(name, folder, recipe, newest.get(name)))
    return {
        "regime": _regime(False),
        "members": rows,
        "other_regime_members": without_stars,
        "universal": list(registry["universal"]),
        "archived": ensemble_registry.archived_members(base, Config.TRACKING_DIR),
    }


def _scored(name: str, folder: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """``(row fields, PSNR-vs-knee curve)`` of a universal model from the score store."""
    scores = score_store.read_scores()
    entry = scores["models"].get(name)
    if not entry:
        return {"knee_integrated": None, "score_stale": None}, None
    stale = (entry.get("fingerprint") != member_fingerprint(folder)
             or not score_store.identity_matches(scores.get("identity"), score_store.score_identity()))
    values = [tolerant.finite(v) for v in entry.get("integrated") or []]
    finite = [v for v in values if v is not None]
    fields = {"knee_integrated": {**dict(zip(BAND_NAMES, values, strict=False)),
                                  "mean": float(np.mean(finite)) if finite else None},
              "score_stale": stale}
    curve = score_store.mean_curve(name)
    if curve is None:
        return fields, None
    model = {"id": "universal", "kind": "member", "label": ensemble_registry.member_label(name),
             "psnr": np.round(curve, 4).tolist(),
             "integrated": np.round(integrated_psnr(curve), 4).tolist()}
    return fields, {"knees": list(KNEE_GRID_E), "bands": list(BAND_NAMES), "stale": stale, "models": [model]}


def member_detail(name: str, jobs: Sequence[dict] = ()) -> dict[str, Any] | None:
    """One model's inspector payload: its row, its training series and, for a
    scored universal model, its PSNR-vs-knee curve (``knee``; the row then
    has ``knee_integrated`` and ``score_stale``).

    ``class`` is ``universal`` or ``member``, for an archived model the one it
    had; ``universal`` says whether it is a registered universal model now. A
    model without a local checkpoint (archived, or not pulled yet) has no row.
    ``None`` for a name the registry has never seen. ``jobs`` as in
    :func:`members_payload`."""
    name = ensemble_registry.member_name(name)
    base = locations.ensemble_dir()
    registry = ensemble_registry.load_registry(base)
    tombstone = next((t for t in ensemble_registry.archived_members(base, Config.TRACKING_DIR)
                      if t.get("name") == name), None)
    active, universal = name in registry["active"], name in registry["universal"]
    if not active and not universal and tombstone is None:
        return None
    folder = os.path.join(base, name)
    was_universal = not active and tombstone is not None and (
        ensemble_registry.tombstone_class(tombstone) == ensemble_registry.UNIVERSAL_CLASS)
    out: dict[str, Any] = {
        "name": name, "label": ensemble_registry.member_label(name),
        "active": active, "archived": tombstone,
        "class": "universal" if universal or was_universal else "member",
        "universal": universal,
        "regime": _regime(ensemble_registry.member_is_starless(folder)),
        "row": None, "curves": None, "knee": None}
    if not (active or universal) or not checkpoint_exists(folder):
        return out
    out["row"] = _row(name, folder, model_details.read_origin(folder), jobs_by_member(jobs).get(name))
    out["curves"] = training_curves.training_series(folder)
    if universal:
        fields, out["knee"] = _scored(name, folder)
        out["row"].update({"class": "universal", **fields})
    return out
