"""What the evaluation pages show of a finished evaluation: its objects, their models and their files.

An evaluation writes one folder with ``manifest.csv`` and one sub-folder per object; the results pulled
from FASRC are such folders below :data:`~euclid_polish.config.Config.EVAL_RESULTS_DIR`.
"""

from __future__ import annotations

import csv
import glob
import os
import re
from collections.abc import Mapping
from typing import Any

from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.eval import catalog_runner, power_spectrum
from euclid_polish.eval.model_identity import current_eval_identity, object_model_state, read_model_identity
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.io import tolerant
from euclid_polish.sky.observation.q1_fields import q1_field_for
from euclid_polish.web.errors import Refused
from euclid_polish.web.helpers import sky_records
from euclid_polish.web.helpers.paths import _sky_records_local_dir

#: The angular power-spectrum curves written beside its PNG (the interactive plot).
POWER_SPECTRUM_JSON = "angular_power_spectrum.json"
#: Object sub-directory names (``out_subdir``): one path segment, no dot-files.
_SAFE_OBJECT = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,219}$")
#: Manifest grade → object kind.
_KINDS = {"A": "lens", "B": "lens", "C": "lens", "gal": "galaxy",
          "syn-lens": "synthetic", "syn-gal": "synthetic"}
#: The object FITS offered for download (tier → file).
_DOWNLOADS = {"LR": "original_stack.fits", "SR": "SR.fits", "mean": "mean.fits",
              "HR": "HR.fits", "BHR": "BHR.fits", "std": "std.fits"}
#: SR.fits header cards shown on the object card (provenance + geometry).
_SR_CARDS = ("OBJECT", "BANDS", "BUNIT", "CKPT", "ASINH", "RA", "DEC", "CSIZE",
             "SRCX", "SRCY", "PROVID", "PROVKIND", "PROVGIT")


def read_manifest(run_dir: str) -> list[dict[str, str]]:
    """The rows of an evaluation's ``manifest.csv``, none when there is no such file."""
    path = os.path.join(run_dir, "manifest.csv")
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _is_ok(row: dict[str, Any]) -> bool:
    return str(row.get("ok", "")).strip().lower() == "true"


def _identity_payload(identity: Mapping[str, Any]) -> dict[str, Any]:
    labels = list(identity.get("member_labels") or [])
    return {"n_members": len(labels), "member_labels": labels,
            "combiner_kind": identity.get("combiner_kind"),
            "combiner_fingerprint": identity.get("combiner_fingerprint")}


def _enrich_row(row: dict[str, Any], run_dir: str,
                identity: Mapping[str, Any] | None) -> dict[str, Any]:
    """A manifest row + ``kind``, ``field``, the SR's model ``state`` against
    ``identity`` (``current|stale|unknown``, ``null`` for a failed object),
    ``state_reason``, the recorded model (``n_members``, ``combiner_kind``),
    ``tiers`` on disk, the viewer object id and the real-tile ref."""
    out = dict(row)
    sub = str(row.get("out_subdir") or row.get("id") or "")
    grade = str(row.get("grade") or "").strip()
    ra, dec = tolerant.finite(row.get("ra")), tolerant.finite(row.get("dec"))
    kind = _KINDS.get(grade, "synthetic" if grade.startswith("syn") else "lens")
    out.update({"kind": kind, "field": q1_field_for(ra, dec) if ra is not None and dec is not None
                else None, "viewer_id": sub or None, "realtile": None, "state": None,
                "state_reason": None, "n_members": None, "combiner_kind": None, "tiers": []})
    if not (_is_ok(row) and sub and _SAFE_OBJECT.fullmatch(sub)):
        return out
    obj_dir = os.path.join(run_dir, sub)
    state = object_model_state(obj_dir, identity)
    out.update({"state": state["state"], "state_reason": state["reason"],
                "n_members": state["n_members"], "combiner_kind": state["combiner_kind"],
                "tiers": [tier for tier, name in _DOWNLOADS.items()
                          if os.path.isfile(os.path.join(obj_dir, name))]})
    if kind != "synthetic" and ra is not None and dec is not None:
        out["realtile"] = f"eval/{sub}"
    return out


def run_summary(run_dir: str, run_name: str) -> dict[str, Any]:
    """Summary for one resolved evaluation run directory: every manifest row
    enriched (:func:`_enrich_row`), the model an evaluation would load now
    (``current``), state ``counts`` and per-grade ``groups`` of the ok rows."""
    identity = current_eval_identity()
    rows = [_enrich_row(r, run_dir, identity) for r in read_manifest(run_dir)]
    ok_rows = [r for r in rows if _is_ok(r)]
    counts = {"current": 0, "stale": 0, "unknown": 0}
    groups: dict[str, int] = {}
    for r in ok_rows:
        if r.get("state") in counts:
            counts[str(r["state"])] += 1
        grade = str(r.get("grade") or "").strip() or "—"
        groups[grade] = groups.get(grade, 0) + 1
    mani = os.path.join(run_dir, "manifest.csv")
    return {
        "name": run_name,
        "run": run_name,
        "rows": rows,
        "n": len(rows),
        "n_ok": len(ok_rows),
        "mtime": os.path.getmtime(mani) if os.path.isfile(mani) else 0,
        "current": _identity_payload(identity or {}),
        "counts": counts,
        "groups": groups,
        "columns": list(catalog_runner.MANIFEST_COLS),
    }


def _provenance(obj_dir: str) -> list[dict[str, Any]]:
    """The SR's provenance sidecars (``*.srcutoutartifact.json``), newest first."""
    out = []
    for path in glob.glob(os.path.join(obj_dir, "*.srcutoutartifact.json")):
        record = tolerant.read_json(path)
        if record is None:
            continue
        git = record.get("git")
        git = git if isinstance(git, dict) else {}
        out.append({"id": record.get("id"), "created_at": record.get("created_at"),
                    "produced_by": record.get("produced_by"),
                    "git": git.get("short"), "dirty": git.get("dirty"),
                    "descriptors": record.get("descriptors"),
                    "file": os.path.basename(path)})
    out.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
    return out


def _sr_header(obj_dir: str) -> dict[str, Any]:
    path = os.path.join(obj_dir, "SR.fits")
    try:
        header = fits.getheader(path)
    except (OSError, ValueError):
        return {}
    return {card: header[card] for card in _SR_CARDS if card in header}


def object_card(run_dir: str, sub: str) -> dict[str, Any]:
    """Everything recorded about one object; :class:`.Refused` for a bad (400) or unknown (404) name."""
    obj_dir = os.path.realpath(os.path.join(run_dir, sub))
    if not _SAFE_OBJECT.fullmatch(sub) or os.path.dirname(obj_dir) != os.path.realpath(run_dir):
        raise Refused(f"bad object id {sub!r}")
    rows = read_manifest(run_dir)
    row = next((r for r in rows if str(r.get("out_subdir") or r.get("id")) == sub), None)
    if row is None and not os.path.isdir(obj_dir):
        raise Refused(f"unknown evaluation object {sub!r}", 404)
    identity = current_eval_identity()
    enriched = _enrich_row(row or {"id": sub, "out_subdir": sub, "ok": "True"},
                           run_dir, identity)
    files = []
    if os.path.isdir(obj_dir):
        for name in sorted(os.listdir(obj_dir)):
            full = os.path.join(obj_dir, name)
            if os.path.isfile(full) and not name.startswith("."):
                stat = os.stat(full)
                files.append({"name": name, "bytes": stat.st_size, "mtime": stat.st_mtime})
    rel = os.path.relpath(obj_dir, os.path.realpath(Config.EVAL_RESULTS_DIR))
    return {
        **enriched,
        "id": str((row or {}).get("id") or sub),
        "out_subdir": sub,
        "row": row,
        "members": read_model_identity(obj_dir),
        "current": _identity_payload(identity or {}),
        "files": files,
        "provenance": _provenance(obj_dir),
        "sr_header": _sr_header(obj_dir),
        "downloads": {tier: f"/eval-files/{rel}/{name}" for tier, name in _DOWNLOADS.items()
                      if os.path.isfile(os.path.join(obj_dir, name))},
        "viewer": {"collection": "evaluation", "id": sub},
    }


def shared_run_summary() -> dict[str, Any]:
    """Summary for the root shared evaluation store."""
    return run_summary(Config.EVAL_RESULTS_DIR, "eval_results")


def list_runs() -> list[dict[str, Any]]:
    """Evaluation runs that landed as sub-dirs of EVAL_RESULTS_DIR.

    The local grouped run writes one shared store (root ``manifest.csv``, see
    ``shared_run_summary``), but the remote ``eval_results/`` pulled by the
    FASRC sync is organized per-catalog (``eval_results/<catalog>/manifest.csv``).
    This enumerates those run sub-dirs so the sync route can report how many
    appeared. Newest first by manifest mtime.
    """
    root = Config.EVAL_RESULTS_DIR
    runs: list[dict[str, Any]] = []
    if not os.path.isdir(root):
        return runs
    for name in sorted(os.listdir(root)):
        rd = os.path.join(root, name)
        if os.path.dirname(os.path.realpath(rd)) != os.path.realpath(root):
            continue
        mani = os.path.join(rd, "manifest.csv")
        if not (os.path.isdir(rd) and os.path.isfile(mani)):
            continue
        rows = read_manifest(rd)
        n_ok = sum(_is_ok(r) for r in rows)
        runs.append({
            "name":  name,
            "n":     len(rows),
            "n_ok":  n_ok,
            "mtime": os.path.getmtime(mani),
        })
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return runs


def power_spectrum_is_current(run_dir: str) -> bool:
    """Whether the cached angular power spectrum (the curves JSON beside its
    PNG) was measured against the record the production SR is scored against
    now: the same kind (``power_spectrum.SPECTRUM_TARGET_KIND``) and, while
    that record is synced, the same content fingerprint. A cache without that
    identity, or of another record or an older copy of it, is stale."""
    cached = tolerant.read_json(os.path.join(run_dir, POWER_SPECTRUM_JSON))
    if cached is None:
        return False
    target, subset = cached.get("target"), cached.get("subset")
    if (not isinstance(target, dict) or subset not in sky_records.SUBSETS
            or target.get("kind") != power_spectrum.SPECTRUM_TARGET_KIND):
        return False
    path = tfrecord_path(_sky_records_local_dir(), power_spectrum.spectrum_target_name(subset))
    try:
        return sky_records.records_fingerprint(path) == target.get("fingerprint")
    except OSError:
        return True     # the record is not synced: nothing newer to measure against
