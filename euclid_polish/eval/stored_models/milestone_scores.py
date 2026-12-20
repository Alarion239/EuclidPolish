"""The scores of milestone checkpoints, on the test fields of the universal models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from euclid_polish.config import Config
from euclid_polish.eval.stored_models import model_specs, score_store, scoring
from euclid_polish.io import atomic as atomic_files
from euclid_polish.io import fasrc_cache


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
    entry, curves, fields, record = scoring.score_model(
        cap, model_specs.milestone_label(member, step), identity, fasrc_cache.records_local_dir(),
        done=0, total=len(identity["indices"]))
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


