"""Files and archive fields behind the population comparison, and their fingerprint."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from euclid_polish.eval.real_tiles import archive_fields
from euclid_polish.image.records import tfrecord_offsets
from euclid_polish.io.checksums import file_sha256
from euclid_polish.io.fasrc_cache import records_local_dir

_SOURCE_KEYS = (
    "source_release",
    "source_plan_fingerprint",
    "source_manifest_sha256",
    "sample_count",
    "comparison_sample_count",
    "planned_sample_count",
    "parent_count",
    "fields",
    "bands",
    "tile_size",
)


def record_files() -> list[Path]:
    """The local records of the observed test and validation fields."""
    return _present(f"dirty_{split}.tfrecord" for split in ("test", "validate"))


def source_catalogs(*, include_training: bool = False) -> list[Path]:
    """The local source lists of the test and validation fields, and of the training fields on request."""
    splits = ("test", "validate", "train") if include_training else ("test", "validate")
    return _present(f"sources_{split}.csv" for split in splits)


def _present(names: Iterable[str]) -> list[Path]:
    folder = Path(records_local_dir())
    return [folder / name for name in names if (folder / name).is_file()]


def field_count(record: Path) -> int:
    """Number of readable fields in a record file."""
    return len(tfrecord_offsets(os.fspath(record))[0])


def archive_unavailable_reason(state: dict[str, Any]) -> str | None:
    """Why the Euclid fields cannot be compared now; ``None`` when they can.

    ``state`` is the answer of :func:`archive_fields.availability`.
    """
    if all(state.get(key) for key in ("valid", "ready", "complete", "current")):
        return None
    reasons = "; ".join(str(reason) for reason in state.get("reasons") or () if reason)
    if reasons:
        return reasons
    if not state.get("ready"):
        return "multipoint Euclid archive collection is not ready"
    if not state.get("complete"):
        return "multipoint Euclid archive collection is incomplete"
    return "multipoint Euclid archive collection is not current"


def archive_source_summary(state: dict[str, Any]) -> dict[str, Any]:
    """Where the Euclid fields come from and how many there are."""
    return {key: state.get(key) for key in _SOURCE_KEYS if state.get(key) is not None}


def comparison_input_state(archive_state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Identity of everything a comparison reads, and one fingerprint of it.

    Parameters
    ----------
    archive_state : dict, optional
        The answer of :func:`archive_fields.availability` when the caller has it already.
    """
    archive = archive_state or archive_fields.availability()
    synthetic = _synthetic_input_state()
    archive_identity = {"collection_fingerprint": archive.get("collection_fingerprint")}
    return {
        "fingerprint": _fingerprint({
            "synthetic_fingerprint": synthetic["fingerprint"],
            "archive": archive_identity,
        }),
        "synthetic": synthetic,
        "archive": {
            **archive_identity,
            "ready": archive_unavailable_reason(archive) is None,
            "manifest_fingerprint": archive.get("manifest_fingerprint"),
            "source_summary": archive_source_summary(archive),
        },
    }


def _synthetic_input_state() -> dict[str, Any]:
    current = source_catalogs()
    training = [path for path in source_catalogs(include_training=True) if path not in current]
    files = {
        "records": _input_files(record_files()),
        "current_sources": _input_files(current),
        "training_sources": _input_files(training),
    }
    identity = {
        name: [{key: row[key] for key in ("role", "size_bytes", "sha256")} for row in rows]
        for name, rows in files.items()
    }
    return {**files, "fingerprint": _fingerprint(identity)}


def _input_files(paths: Sequence[Path]) -> list[dict[str, Any]]:
    return [
        {
            "role": path.stem,
            "path": os.fspath(path.resolve()),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in paths
    ]


def _sha256(path: Path) -> str:
    stat = path.stat()
    return _sha256_of_state(
        os.fspath(path.resolve()),
        (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


@lru_cache(maxsize=64)
def _sha256_of_state(path: str, _state: tuple[int, ...]) -> str:
    """The records have gigabytes, so a file is read again only when its state on disk changed."""
    return file_sha256(path)


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
