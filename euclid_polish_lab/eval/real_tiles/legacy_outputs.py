"""Super-resolved files that predate the output store, read where they lie."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from euclid_polish_lab.eval.stored_models import checkpoints, model_specs

#: ``combiner_kind`` of a record without a spec → the spec it is an output of.
_KIND_SPECS = {
    "spatial_gate": model_specs.SPEC_PRODUCTION,
    "raw_incremental_minmeanmax_rbf": model_specs.SPEC_RBF,
}
#: Kinds whose outputs one network made.
_NETWORK_KINDS = ("member", "universal", "milestone")


def legacy_spec(record: Mapping[str, Any]) -> str | None:
    """The model spec a legacy SR record is an output of: its recorded
    ``spec``, else the one of its ``combiner_kind``; ``None`` when neither
    names a model."""
    raw = record.get("spec")
    if raw:
        with contextlib.suppress(ValueError):
            return model_specs.canonical_spec(str(raw))
    return _KIND_SPECS.get(str(record.get("combiner_kind") or ""))


def _mtime_iso(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
    except OSError:
        return None


def legacy_record(inference: Mapping[str, Any] | None, *, directory: Path, origin: str,
                  ) -> dict[str, Any] | None:
    """One SR outside the output store (a NEXUS tile / pair ``inference``
    record) as a sidecar of that store, or ``None`` when its file is missing.

    ``fingerprint`` is the recorded ``spec_fingerprint`` or, for an older
    record of one network, rebuilt from its checkpoint fingerprint
    (:func:`.checkpoints.spec_fingerprint`), so its state is decided exactly
    like a store output's. It stays ``None`` for an output of several networks
    that recorded none.
    """
    if not isinstance(inference, Mapping):
        return None
    files = inference.get("files")
    relative = files.get("starfull") if isinstance(files, Mapping) else None
    if not isinstance(relative, str) or not relative or not (directory / relative).is_file():
        return None
    spec = legacy_spec(inference)
    fps = [None if value is None else str(value)
           for value in inference.get("member_fingerprints") or []]
    labels = [str(value) for value in inference.get("member_labels") or []]
    kind = model_specs.spec_kind(spec) if spec else None
    fingerprint = inference.get("spec_fingerprint") or None
    if fingerprint is None and kind in _NETWORK_KINDS and len(labels) == len(fps) == 1:
        fingerprint = checkpoints.spec_fingerprint(kind, labels[0], fps[0])
    return {
        "spec": spec, "slug": model_specs.spec_slug(spec) if spec else None,
        "kind": kind,
        "label": str(inference.get("combiner_label") or spec or "legacy SR"),
        "fingerprint": fingerprint,
        "member_labels": labels, "member_fingerprints": fps,
        "member_count": len(labels) or len(fps),
        "combiner_kind": inference.get("combiner_kind"),
        "combiner_fingerprint": inference.get("combiner_fingerprint"),
        "identity": {key: inference.get(key) for key in (
            "combiner_kind", "combiner_fingerprint", "member_fingerprints")},
        "shape": inference.get("shape"), "file": relative,
        "path": str(directory / relative), "created": _mtime_iso(directory / relative),
        "origin": origin, "legacy": True, "experiment_id": None, "lr_sha": None,
    }


def legacy_outputs(*records: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    return {record["spec"]: record for record in records
            if record is not None and record.get("spec")}
