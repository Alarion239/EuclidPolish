"""Milestones of long runs, pulled from FASRC.

The library keeps and scores them (:mod:`~euclid_polish_lab.eval.stored_models.milestones`,
:mod:`~euclid_polish_lab.eval.stored_models.milestone_scores`). Its functions have names here too, for
``scripts/process_milestones.py`` and for analysis scripts outside the package, which also use
:func:`load` and ``parse_spec``.
"""

from __future__ import annotations

import shlex
from typing import Any

from euclid_polish.io import tolerant
from euclid_polish.observability.training_log import TrainingLog
from euclid_polish_lab.ensemble import EnsembleModel
from euclid_polish_lab.eval.stored_models import milestone_scores, model_specs
from euclid_polish_lab.eval.stored_models.milestone_scores import read_scores, score_milestone
from euclid_polish_lab.eval.stored_models.milestones import (
    METADATA,
    local_members,
    local_root,
    local_steps,
    materialize,
    member_root,
    step_dirname,
)
from euclid_polish_lab.eval.stored_models.model_specs import milestone_spec as spec_for
from euclid_polish_lab.eval.stored_models.model_specs import parse_milestone_spec as parse_spec
from euclid_polish_lab.web import fasrc_config, remote
from euclid_polish_lab.web.fasrc_mirror import remote_ensemble_dir
from euclid_polish_lab.web.helpers import milestone_reference, panel

score = score_milestone


def load(member: str, step: int) -> EnsembleModel:
    """One milestone with the ``member_arrays`` that the analysis scripts call."""
    return EnsembleModel(materialize(member, step), labels=[member], include_universal=True)


def pull(member: str) -> list[int]:
    """Copy ``member``'s milestones (and its metadata and training log) from
    FASRC; returns the steps that arrived new. Needs the FASRC connection."""
    ssh = remote.STATE.ssh
    if ssh is None:
        raise RuntimeError("not connected to FASRC")
    before = set(local_steps(member))
    base = f"{remote_ensemble_dir(fasrc_config.load()).rstrip('/')}/{member}"
    root = member_root(member)
    rc, out, err = ssh.run(f"test -d {shlex.quote(base + '/milestones')} && echo yes || echo no", timeout=60)
    if (out or "").strip() == "yes":
        rc, _out, err = ssh.rsync_pull(f"{base}/milestones/", str(root / "milestones"), timeout=1800)
        if rc != 0:
            raise RuntimeError(f"rsync of {member}/milestones failed: {err.strip()[:300]}")
    for name in (*METADATA, TrainingLog.FILENAME):
        ssh.rsync_pull(f"{base}/{name}", str(root), timeout=600)
    return [s for s in local_steps(member) if s not in before]


def _knee_scan(model: dict[str, Any]) -> list[dict[str, float]]:
    """A model's ½-coherence resolution (arcsec) against JWST at each
    surface brightness of its knee scan."""
    out = []
    for e in model.get("knee_scan") or []:
        res = e.get("resolution_coherence") or {}
        if res.get("arcsec") is not None and e.get("sb") is not None:
            out.append({"multiple": float(e.get("multiple", 0.0)), "sb": float(e["sb"]),
                        "arcsec": float(res["arcsec"])})
    return out


def unscored() -> list[dict[str, Any]]:
    """``{spec, model_id, step, final}`` of every local milestone without a score,
    by model then step; ``final`` = the last step pulled for that model."""
    out = []
    for member in local_members():
        if not panel.in_panel(member):
            continue
        steps = local_steps(member)
        scored = read_scores(member).get("steps") or {}
        out.extend({"spec": model_specs.milestone_spec(member, step), "model_id": member,
                    "step": step, "final": step == steps[-1]}
                   for step in steps if str(step) not in scored)
    return out


def report_payload() -> dict[str, Any]:
    """Models › Universal › Milestones: every member with scored milestones,
    per step its synthetic score (∫PSNR per band and their mean, training
    hours, learned output knees), and per band the JWST resolution knee
    scans of its milestones beside the reference models measured in the same
    reports (production, other universal models, the input), with
    ``reference``: which model that ``production`` was and when
    (:mod:`.milestone_reference`). Local files only."""
    paths = {band: milestone_scores.resolution_dir() / f"resolution_{band}.json"
             for band in milestone_scores.RESOLUTION_BANDS}
    reports = {band: tolerant.read_json(path) or {} for band, path in paths.items()}
    productions = {band: milestone_reference.production_reference(paths[band], rep["models"]["production"])
                   for band, rep in reports.items() if (rep.get("models") or {}).get("production")}
    members = []
    for path in sorted(milestone_scores.scores_dir().glob("member_*.json")):
        member = path.stem
        if not panel.in_panel(member):
            continue
        steps = milestone_scores.read_scores(member).get("steps") or {}
        rows = []
        for key in sorted(steps, key=int):
            e = steps[key]
            rows.append({"step": int(key), "spec": model_specs.milestone_spec(member, int(key)),
                         "mean": e.get("mean"), "integrated": e.get("integrated"),
                         "hours": e.get("scored_hours"), "learned_knees": e.get("learned_knees"),
                         "scored_at": e.get("scored_at")})
        resolution = {}
        for band, rep in reports.items():
            own = f"{model_specs.MILESTONE_PREFIX}{member}@"
            models = {spec: _knee_scan(m) for spec, m in (rep.get("models") or {}).items()
                      if spec.startswith(own)
                      or (model_specs.spec_kind(spec) != "milestone" and panel.is_panel_spec(spec))}
            if any(spec.startswith(own) for spec in models):
                meta = rep.get("meta") or {}
                resolution[band] = {"jwst_filter": meta.get("jwst_filter"),
                                    "noise_sb": meta.get("euclid_noise_sb"),
                                    "models": {k: v for k, v in models.items() if v},
                                    "reference": productions.get(band)}
        if rows:
            members.append({"member": member, "steps": rows, "resolution": resolution})
    return {"members": members}


__all__ = [
    "load",
    "local_members",
    "local_root",
    "local_steps",
    "materialize",
    "parse_spec",
    "pull",
    "read_scores",
    "report_payload",
    "score",
    "spec_for",
    "step_dirname",
    "unscored",
]
