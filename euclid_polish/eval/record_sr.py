"""The super-resolved cubes of the record splits and the model that made them.

The cubes are ``<vis>/sky_sr/sr_<split>_NNNN.npy``. A per-split manifest records the
identity of the model and the state of the input records, so :func:`sr_state` can tell
whether the cubes are current, stale, partial, missing or of unknown origin.
"""
from __future__ import annotations

import contextlib
import glob
import json
import os
import time
from collections.abc import Mapping
from typing import Any

from euclid_polish import ensemble_registry
from euclid_polish.config import Config
from euclid_polish.image.records import record_count, records_fingerprint
from euclid_polish.io import atomic
from euclid_polish.provenance.records import Artifact, Format


def sky_sr_dir() -> str:
    """Local directory holding generated sky SR cubes (one ``.npy`` each)."""
    return os.path.join(Config.VIS_DIR, "sky_sr")


def sr_path(subset: str, idx: int) -> str:
    return os.path.join(sky_sr_dir(), f"sr_{subset}_{int(idx):04d}.npy")


def sr_count(subset: str) -> int:
    """How many SR cubes have been generated for ``subset``."""
    return len(glob.glob(os.path.join(sky_sr_dir(), f"sr_{subset}_*.npy")))


def sr_manifest_path(subset: str) -> str:
    return os.path.join(sky_sr_dir(), f"sr_{subset}.json")


def _records_stamp(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    try:
        st = os.stat(path)
        fingerprint = records_fingerprint(path)
    except OSError:
        return None
    return {"name": os.path.basename(path), "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns),
            "fingerprint": fingerprint}


def _records_changed(recorded: Mapping[str, Any], now: Mapping[str, Any]) -> bool:
    """Whether the input records differ from the ones an SR was made from: by
    content fingerprint, or by size alone for a manifest that predates it
    (never by mtime — a re-sync of unchanged records touches it)."""
    if recorded.get("size") != now.get("size"):
        return True
    was = recorded.get("fingerprint")
    return bool(was) and was != now.get("fingerprint")


def write_sr_manifest(subset: str, identity: Mapping[str, Any] | None, records_path: str | None,
                      *, count: int, model_label: str | None = None) -> dict[str, Any]:
    """Record which model made ``subset``'s SR cubes from which records."""
    manifest = {
        "subset": subset, "count": int(count), "model_label": model_label,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "identity": dict(identity) if identity else None,
        "records": _records_stamp(records_path),
    }
    atomic.write_json(sr_manifest_path(subset), manifest, indent=1)
    return manifest


def read_sr_manifest(subset: str) -> dict[str, Any] | None:
    try:
        with open(sr_manifest_path(subset)) as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def clear_sr(subset: str) -> int:
    """Delete ``subset``'s SR cubes and manifest; the number of cubes removed."""
    removed = 0
    for path in glob.glob(os.path.join(sky_sr_dir(), f"sr_{subset}_*.npy")):
        try:
            os.remove(path)
            removed += 1
        except OSError:
            pass
    with contextlib.suppress(OSError):
        os.remove(sr_manifest_path(subset))
    return removed


def _production_name(identity: Mapping[str, Any]) -> str:
    """How an SR identity's model reads in a reason."""
    kind = identity.get("combiner_kind") or None
    labels = list(identity.get("member_labels") or [])
    if kind == "universal" and len(labels) == 1:
        return f"universal model {str(labels[0]).split('·')[0]}"
    if kind:
        return f"the {kind} combiner"
    return "the member mean"


def sr_state(subset: str, current: Mapping[str, Any] | None,
             records_path: str | None) -> dict[str, Any]:
    """The SR tier of one split against the model an SR run would load now
    (``current`` identity, ``None`` = unknown) and the input records:
    ``{state: current|stale|partial|missing|unknown, reasons, count,
    records_count, manifest}``."""
    count = sr_count(subset)
    records_count = record_count(records_path) if records_path and os.path.exists(records_path) else None
    manifest = read_sr_manifest(subset)
    out: dict[str, Any] = {"count": count, "records_count": records_count, "manifest": manifest,
                           "reasons": []}
    if count == 0:
        return {**out, "state": "missing"}
    if manifest is None:
        return {**out, "state": "unknown",
                "reasons": ["the SR predates model tracking — regenerate to verify it"]}
    reasons: list[str] = []
    recorded = manifest.get("identity") or {}
    if current and recorded:
        was, now = list(recorded.get("member_labels") or []), list(current.get("member_labels") or [])
        was_name, now_name = _production_name(recorded), _production_name(current)
        if was_name != now_name and "universal" in (recorded.get("combiner_kind"),
                                                    current.get("combiner_kind")):
            reasons.append(f"production changed ({was_name} → {now_name})")
        else:
            if was != now:
                reasons.append(f"members changed ({len(was)} → {len(now)} STARFULL members)")
            if (recorded.get("combiner_kind") or None) != (current.get("combiner_kind") or None):
                reasons.append(f"combiner changed ({recorded.get('combiner_kind') or 'mean'} → "
                               f"{current.get('combiner_kind') or 'mean'})")
            elif ((recorded.get("combiner_fingerprint") or None)
                  != (current.get("combiner_fingerprint") or None)):
                reasons.append("the production model was retrained"
                               if current.get("combiner_kind") == "universal"
                               else "the production combiner was refitted")
    stamp, now_stamp = manifest.get("records"), _records_stamp(records_path)
    if stamp and now_stamp and _records_changed(stamp, now_stamp):
        reasons.append("the records were regenerated since the SR")
    if reasons:
        return {**out, "state": "stale", "reasons": reasons}
    if records_count is not None and count < records_count:
        return {**out, "state": "partial",
                "reasons": [f"{count} of {records_count} records have an SR"]}
    return {**out, "state": "current"}


def checkpoint_present(checkpoint: str | None = None) -> bool:
    """True when a usable model is on disk (cheap; no TensorFlow import).

    With no argument this asks the ensemble registry — THE model is the
    ensemble, so "a checkpoint exists" means "at least one active member".
    An explicit ``checkpoint`` dir keeps the old single-dir probe (a TF
    checkpoint dir carries a ``checkpoint`` pointer file plus per-step
    ``*.index`` shards).
    """
    if checkpoint is None:
        base = ensemble_registry.default_ensemble_dir()
        return bool(ensemble_registry.load_registry(base)["active"])
    if not os.path.isdir(checkpoint):
        return False
    return (os.path.isfile(os.path.join(checkpoint, "checkpoint"))
            or bool(glob.glob(os.path.join(checkpoint, "*.index"))))


def record_sr_cube(store, npy_path: str, subset: str, idx: int, *,
                   model_id=None, input_id=None, produced_by=None,
                   git=None, sidecar_dir: str | None = None) -> Artifact:
    """Persist an SR-cutout :class:`Artifact` for one SR cube, next to the data.

    Parents are ``(model_id, input_id)`` (whichever are known) so the cube can
    later be told apart from a stale one. The sidecar is named by the artifact's
    id; the ``.npy`` keeps its viewer-visible name.
    """
    parents = tuple(p for p in (model_id, input_id) if p is not None)
    art = Artifact.sr_cutout(
        id=store.mint(), git=git, produced_by=produced_by,
        format=Format.NPY, path=npy_path, parents=parents,
        descriptors={"subset": subset, "index": int(idx)},
    )
    store.put(art, sidecar_dir=sidecar_dir or sky_sr_dir())
    return art
