"""The scores of milestone checkpoints, on the test fields of the universal models."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from euclid_polish.config import Config
from euclid_polish.eval.stored_models import milestones, model_specs, score_store, scoring
from euclid_polish.io import atomic as atomic_files
from euclid_polish.io import fasrc_cache, tolerant


def scores_dir() -> Path:
    return Path(score_store.scores_dir()) / "milestones"


def read_scores(member: str) -> dict[str, Any]:
    """``{identity, steps: {"<N>": index entry}}`` (empty when none)."""
    try:
        return json.loads((scores_dir() / f"{member}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"identity": None, "steps": {}}


def score_milestone(cap: scoring.ProgressBar, member: str, step: int) -> dict[str, Any]:
    """Score one milestone on the universal scores' test fields (the exact
    knee-PSNR curves and spectra of Models › Universal); the entry goes to
    ``<scores>/milestones/<member>.json`` and the curves to
    ``<member>@<N>.npz``. A store scored under another identity (fields,
    records, target) is started afresh."""
    identity = score_store.score_identity()
    if identity["records_fp"] is None:
        raise RuntimeError("the test records (dirty_test + hr_test) are not local")
    ensemble = milestones.materialize(member, step)
    member_dir = os.path.join(ensemble, member)
    entry, curves, fields, record = scoring.score_model(
        cap, member, member_dir, identity, fasrc_cache.records_local_dir(),
        done=0, total=len(identity["indices"]), ensemble_dir=ensemble)
    store = scores_dir()
    store.mkdir(parents=True, exist_ok=True)
    index = read_scores(member)
    if index.get("identity") != identity:
        index = {"identity": identity, "steps": {}}
    entry = {**entry, "step": int(step)}
    index["steps"][str(int(step))] = entry
    scoring.save_curves(store, f"{member}@{int(step)}", fields, curves)
    atomic_files.write_json(store / f"{member}.json", index, indent=1)
    atomic_files.write_json(store / f"{member}@{int(step)}.spectra.json", record, default=float)
    return entry


#: The bands of the JWST resolution reports, short → long wavelength.
RESOLUTION_BANDS = ("VIS", "Y_E", "J_E", "H_E")


def resolution_dir() -> Path:
    """Where ``scripts/process_milestones.py --res-dir`` writes the four
    JWST resolution reports (``resolution_<band>.json``)."""
    return Path(Config.DATA_DIR) / "jwst_euclid_overlap" / "milestones"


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


def report_payload() -> dict[str, Any]:
    """Models › Universal › Milestones: every member with scored milestones,
    per step its synthetic score (∫PSNR per band and their mean, training
    hours, learned output knees), and per band the JWST resolution knee
    scans of its milestones beside the reference models measured in the same
    reports (production, other universal models, the input). Local files
    only."""
    reports = {band: tolerant.read_json(resolution_dir() / f"resolution_{band}.json") or {}
               for band in RESOLUTION_BANDS}
    members = []
    for path in sorted(scores_dir().glob("member_*.json")):
        member = path.stem
        if not model_specs.in_panel(member):
            continue
        steps = read_scores(member).get("steps") or {}
        rows = []
        for key in sorted(steps, key=int):
            e = steps[key]
            rows.append({"step": int(key), "spec": milestones.spec_for(member, int(key)),
                         "mean": e.get("mean"), "integrated": e.get("integrated"),
                         "hours": e.get("scored_hours"), "learned_knees": e.get("learned_knees"),
                         "scored_at": e.get("scored_at")})
        resolution = {}
        for band, rep in reports.items():
            models = {spec: _knee_scan(m) for spec, m in (rep.get("models") or {}).items()
                      if spec.startswith(f"milestone:{member}@")
                      or (not spec.startswith("milestone:") and model_specs.is_panel_spec(spec))}
            if any(spec.startswith("milestone:") for spec in models):
                meta = rep.get("meta") or {}
                resolution[band] = {"jwst_filter": meta.get("jwst_filter"),
                                    "noise_sb": meta.get("euclid_noise_sb"),
                                    "models": {k: v for k, v in models.items() if v}}
        if rows:
            members.append({"member": member, "steps": rows, "resolution": resolution})
    return {"members": members}
