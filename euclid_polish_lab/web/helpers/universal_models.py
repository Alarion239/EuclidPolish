"""Universal models (Models › Universal): the trained networks with their
training time and hardware and their score on the test fields.

A universal model is one network that reads every knee of the input stretch
at once (registry class ``universal``). The page lists those from
:data:`~euclid_polish_lab.web.helpers.panel.PANEL_FIRST_MODEL` on.

* **Training time** of a model = Σ ``duration_s`` over every non-baseline row
  of its ``training_log.csv`` — rolled-back windows included (real compute),
  never deduplicated — in hours
  (:mod:`~euclid_polish_lab.eval.stored_models.training_time`); the hardware
  comes from the FASRC job ledger (:func:`hardware`).
* **Scores** and **spectra**: :mod:`~euclid_polish_lab.eval.stored_models.scoring`
  measures them in one pass over the test fields,
  :mod:`~euclid_polish_lab.eval.stored_models.score_store` keeps them.

:func:`universal_payload` (``GET /ensemble/universal.json``) only reads: no
SSH, no TensorFlow, no writes.
"""

from __future__ import annotations

import os
from collections.abc import Iterable

import numpy as np

from euclid_polish.io import tolerant
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.ensemble_registry import member_fingerprint
from euclid_polish_lab.eval.knee_psnr import KNEE_GRID_E
from euclid_polish_lab.eval.stored_models import (
    locations,
    model_details,
    model_specs,
    score_store,
    scoring,
    training_time,
)
from euclid_polish_lab.io import fasrc_cache
from euclid_polish_lab.web.helpers import (
    milestones,
    model_table,
    panel,
    realism_overview,
    training_jobs,
)

# Analysis scripts under data/evaluations/ and docs/ measure fields with these names.
_test_pairs = scoring.field_pairs
_field_truth = scoring.field_truth
_field_curve = scoring.field_curve

#: Hardware label per SLURM partition. ``gpu`` = one full A100-SXM4-80GB;
#: ``gpu_test`` books 4 MIG 3g.20gb slices (for the CPUs) but trains on one.
_HARDWARE_LABELS = {"gpu": "A100", "gpu_test": "A100 MIG slice"}


def _member_names_of(job: dict) -> list[str]:
    out = []
    for raw in job.get("member_names") or []:
        try:
            out.append(ensemble_registry.member_name(raw))
        except ValueError:
            continue
    return out


def ledger_jobs(name: str, jobs: list[dict] | None = None) -> list[dict]:
    """Every ``ensemble_train`` ledger row naming the member — the add/fork
    job that created it (``member_names``) and every continue job that
    resumed it (``members``) — newest first, as
    :func:`~euclid_polish_lab.web.helpers.training_jobs.training_jobs` rows plus
    ``task_index`` (the member's array task in that job)."""
    name = ensemble_registry.member_name(name)
    out = []
    for job in training_jobs.training_jobs() if jobs is None else jobs:
        names = _member_names_of(job)
        if name in names:
            out.append({**job, "task_index": names.index(name)})
    return out


def hardware(name: str, jobs: list[dict] | None = None) -> dict:
    """``{partition, label, jobs}`` a member trained on, from the ledger:
    ``partition`` = the one SLURM partition of its jobs (``"mixed"`` when
    they differ, ``None`` without a ledger row); ``label`` = ``"A100"``
    (``gpu``), ``"A100 MIG slice"`` (``gpu_test``), ``"mixed"`` or ``None``;
    ``jobs`` = the job ids, newest first."""
    found = ledger_jobs(name, jobs)
    partitions = list(dict.fromkeys(str(j["partition"]) for j in found if j.get("partition")))
    labels = {_HARDWARE_LABELS.get(p) for p in partitions}
    if not partitions:
        partition = label = None
    else:
        partition = partitions[0] if len(partitions) == 1 else "mixed"
        label = next(iter(labels)) if len(labels) == 1 else "mixed"
    return {"partition": partition, "label": label,
            "jobs": [str(j.get("jobid") or "") for j in found]}


#: SLURM states after which a member's dir holds a checkpoint to pull.
_PULLABLE_STATES = {"COMPLETED", "TIMEOUT"}


def _state_head(state: str | None) -> str:
    return str(state or "").split(" ", 1)[0].strip().upper()


def _finished(state: str | None) -> bool:
    """A SLURM state that will not change any more (``CANCELLED by …`` too)."""
    head = _state_head(state)
    return bool(head) and head not in model_table.LIVE_JOB_STATES


def _pullable(state: str | None) -> bool:
    """The newest job ended in a state that leaves a checkpoint behind
    (COMPLETED, or TIMEOUT: stopped by the time limit after saving)."""
    return _state_head(state) in _PULLABLE_STATES


def fasrc_universal_rows(jobs: list[dict] | None = None,
                         registry: dict | None = None) -> list[dict]:
    """Universal models the ledger's add/fork jobs created (a fork of a
    universal model is one) that are not here: neither active, tombstoned
    (:func:`~euclid_polish_lab.web.helpers.training_jobs.known_member_names`),
    nor a registered universal model WITH a local checkpoint — a registered
    one without (a pull that failed, or a dir the mirror removed) is listed
    with ``registered: true`` so it can be pulled again. ``{name, jobids,
    state, num_res_blocks, steps, knee, submitted_at, ended_at, partition,
    finished, pullable, registered}`` sorted by name. ``state``,
    ``ended_at`` and ``partition`` are the newest job's; ``finished`` = that
    job reached a final state; ``pullable`` = it ended COMPLETED or TIMEOUT
    (a checkpoint to pull); ``steps`` = the add job's budget, raised to a
    continue job's absolute target."""
    jobs = training_jobs.training_jobs() if jobs is None else jobs
    base = locations.ensemble_dir()
    reg = registry if registry is not None else ensemble_registry.load_registry(base)
    on_disk = {os.path.basename(d) for d in ensemble_registry.universal_member_dirs(base)}
    registered = set(reg["universal"])
    known = training_jobs.known_member_names({**reg, "universal": sorted(registered & on_disk)})
    rows = []
    for name, recipe in sorted(training_jobs.ledger_member_recipes(jobs, base=base).items()):
        if name in known or not ensemble_registry.is_universal_origin(recipe):
            continue
        found = ledger_jobs(name, jobs)
        newest = found[0]
        steps = recipe.get("steps")
        for job in found:
            if (job.get("mode") == "continue" and job.get("continue_basis") == "target"
                    and job.get("target_steps")):
                steps = max(int(steps or 0), int(job["target_steps"]))
        rows.append({
            "name": name, "jobids": [str(j.get("jobid") or "") for j in found],
            "state": newest.get("state"),
            "num_res_blocks": recipe.get("num_res_blocks"), "steps": steps,
            "knee": "learned" if recipe.get("learn_output_knee") else "fixed",
            "submitted_at": found[-1].get("submitted_at"),
            "ended_at": newest.get("ended_at"), "partition": newest.get("partition"),
            "finished": _finished(newest.get("state")),
            "pullable": _pullable(newest.get("state")),
            "registered": name in registered,
        })
    return rows


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(float(value), digits)


def _mean(values: Iterable) -> float | None:
    vals = [v for v in (tolerant.finite(x) for x in values) if v is not None]
    return float(np.mean(vals)) if vals else None


def _universal_reference(name: str, scores: dict, identity_ok: bool) -> dict | None:
    """``{integrated[4], mean, stale, model}`` of the universal model that is
    production, from the universal scores (``None`` until it is scored)."""
    entry = scores["models"].get(name)
    if not entry:
        return None
    integrated = [tolerant.finite(v) for v in entry.get("integrated") or []]
    fresh = entry.get("fingerprint") == member_fingerprint(os.path.join(locations.ensemble_dir(), name))
    return {"integrated": integrated, "mean": _round(tolerant.finite(entry.get("mean"))),
            "stale": not (fresh and identity_ok), "model": name}


def _forked_from(origin: dict) -> dict | None:
    """``{id, hours}`` of the model this one was forked from (``hours`` = its
    training time, ``None`` when its log is not here), else ``None``."""
    number = model_specs.model_number(origin.get("forked_from") or "")
    if number is None:
        return None
    parent = ensemble_registry.member_name(str(number))
    folder = os.path.join(locations.ensemble_dir(), parent)
    if not os.path.isdir(folder):
        folder = str(milestones.local_root() / parent)      # archived: its pulled log
    return {"id": parent, "hours": training_time.train_time(folder)["hours"]}


def _model_row(name: str, d: str, *, jobs: list[dict], by_member: dict,
               scores: dict, identity_ok: bool, production: dict | None) -> dict:
    origin, _problem = model_details.listed_origin(d)
    tt = training_time.train_time(d)
    step = tt["steps"] if tt["steps"] is not None else model_details.last_step(d)
    fingerprint = member_fingerprint(d)
    entry = scores["models"].get(name)
    stored = entry or {}
    fresh = bool(entry) and stored.get("fingerprint") == fingerprint
    score = None
    if entry:
        integrated = [tolerant.finite(v) for v in entry.get("integrated") or []]
        score = {"integrated": integrated, "mean": tolerant.finite(entry.get("mean")),
                 "n_fields": tolerant.as_int(entry.get("n_fields")),
                 "stale": not (fresh and identity_ok), "scored_at": entry.get("scored_at")}
    vs = None
    if score and score["mean"] is not None and production and production["mean"] is not None:
        vs = _round(score["mean"] - production["mean"])
    learned = stored.get("learned_knees") if fresh else None
    progress = model_table.training_progress(step, origin, by_member.get(name))
    return {
        "name": name, "label": ensemble_registry.member_label(name),
        "spec": model_specs.UNIVERSAL_PREFIX + name,
        "class": ensemble_registry.UNIVERSAL_CLASS,
        "num_res_blocks": tolerant.as_int(origin.get("num_res_blocks")),
        "steps": step,
        # The scored checkpoint's step and the training time/steps logged when
        # it was scored (null for entries scored before they were recorded) —
        # kept for a stale score, so the page can place it where it was made.
        "served_step": tolerant.as_int(stored.get("served_step")),
        "scored_hours": tolerant.finite(stored.get("scored_hours")),
        "scored_steps": tolerant.as_int(stored.get("scored_steps")),
        "target_steps": progress["target_steps"], "status": progress["status"],
        "batch_size": tolerant.as_int(origin.get("batch_size")),
        "crops_per_field": tolerant.as_int(origin.get("crops_per_field")),
        "knee": "learned" if origin.get("learned_output_knee") else "fixed",
        "output_knee": tolerant.finite(origin.get("output_knee")),
        "learned_knees": ([tolerant.finite(v) for v in learned] if isinstance(learned, list)
                          else None),
        "jit_compile": bool(origin.get("jit_compile")),
        "mixed_precision": bool(origin.get("mixed_precision")),
        "bootstrap": origin.get("bootstrap"), "seed": origin.get("seed"),
        "train_hours": tt["hours"], "train_rows": tt["rows"],
        "hardware": hardware(name, jobs),
        "fingerprint": fingerprint,
        "score": score, "vs_production_db": vs,
        "created_at": origin.get("created_at"), "commit": origin.get("commit"),
        "noise_model": origin.get("noise_model"), "forked_from": _forked_from(origin),
    }


def _empty_payload() -> dict:
    return {"available": False, "knees": list(KNEE_GRID_E), "bands": list(scoring.BAND_NAMES),
            "integration": {"from_e": KNEE_GRID_E[0], "to_e": KNEE_GRID_E[-1]},
            "identity": None, "production": None, "production_model": None,
            "production_comparable": False, "models": [], "fasrc": [], "notes": [],
            "test_fields": {"generated_at": None, "predates": []}, "unscored": []}


def unscored_milestones(models: list[dict]) -> list[dict]:
    """The local milestones without a score, less those that are the checkpoint of a model in ``models``
    with a current score: the last milestone of a run is the model it left."""
    scored = {(m["name"], m["served_step"]) for m in models if m["score"] and not m["score"]["stale"]}
    return [item for item in milestones.unscored() if (item["model_id"], item["step"]) not in scored]


def universal_payload() -> dict:
    """Models › Universal (``GET /ensemble/universal.json``): every local
    universal model the panel lists with its recipe, training time, hardware
    and test score, the ones still only on FASRC, and production's own score.
    Reads cached files only (no SSH, no TensorFlow, nothing written)."""
    out = _empty_payload()
    base = locations.ensemble_dir()
    registry = ensemble_registry.load_registry(base)
    jobs = training_jobs.training_jobs()
    by_member = model_table.jobs_by_member(jobs)
    scores = score_store.read_scores()
    identity = scores.get("identity") if isinstance(scores.get("identity"), dict) else None
    current = score_store.score_identity()
    identity_ok = score_store.identity_matches(identity, current)
    production_name = ensemble_registry.production_name(base)
    production = (_universal_reference(production_name, scores, identity_ok)
                  if production_name is not None else None)
    targets = panel.universal_targets(base)
    models = [_model_row(name, d, jobs=jobs, by_member=by_member, scores=scores,
                         identity_ok=identity_ok, production=production)
              for name, d in targets.items()]
    fasrc = [row for row in fasrc_universal_rows(jobs, registry)
             if panel.in_panel(row["name"])]
    out.update({
        "available": bool(models or fasrc),
        "identity": identity,
        # production's own score (null until it is scored)
        "production": production,
        "production_model": production_name,
        "production_comparable": production is not None,
        "models": models,
        "fasrc": fasrc,
        "test_fields": realism_overview.records_staleness(fasrc_cache.records_local_dir()),
        "unscored": unscored_milestones(models),
    })
    notes = out["notes"]
    notes.extend(model_details.damaged_origins(targets.values()))
    missing = [n for n in registry["universal"]
               if panel.in_panel(n) and n not in {m["name"] for m in models}]
    if missing:
        notes.append(f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} registered "
                     "but not on disk with a checkpoint (pull in progress, or removed by the "
                     "mirror) — pull again")
    unscored = [m["name"] for m in models if m["score"] is None]
    if unscored:
        notes.append(f"{len(unscored)} universal model(s) not scored yet: "
                     + ", ".join(unscored) + " — run “Score”")
    stale = [m["name"] for m in models if m["score"] and m["score"]["stale"]]
    if stale:
        notes.append(f"{len(stale)} score(s) stale (checkpoint, test fields or records changed): "
                     + ", ".join(stale))
    if current.get("records_fp") is None:
        notes.append("the test records are not local — scores cannot be checked against "
                     "them (sync them on Synthetic › Records)")
    if production_name is None:
        notes.append("no universal model is production — make one production from its row")
    notes.append("training time = Σ duration_s of every training_log.csv row (rolled-back "
                 "windows included); A100 MIG-slice hours are wall hours, not "
                 "A100-equivalent")
    return out


def job_universal_score(cap, *, members: list[str] | None = None, force: bool = False,
                        spectra: bool = False) -> dict:
    """:func:`~euclid_polish_lab.eval.stored_models.scoring.score_universal_models`
    as a local job (``kind="universal-score"``): the job ``cap`` shows its
    progress and captures what it prints."""
    names = list(panel.universal_targets()) if members is None else members
    return scoring.score_universal_models(cap, members=names, force=force, spectra=spectra,
                                          log=print).to_dict()


__all__ = [
    "fasrc_universal_rows",
    "hardware",
    "job_universal_score",
    "ledger_jobs",
    "universal_payload",
]
