"""Files and archive fields behind the population comparison, and their fingerprint."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from euclid_polish.eval.real_tiles import archive_fields
from euclid_polish.io import fs_stamp
from euclid_polish.population.fields.geometry import TILE_SIZE
from euclid_polish.web.helpers.paths import _sky_records_local_dir


def synthetic_paths(
    *,
    include_training: bool = False,
) -> tuple[list[Path], list[Path]]:
    root = Path(_sky_records_local_dir())
    records = [
        root / f"dirty_{subset}.tfrecord"
        for subset in ("test", "validate")
        if (root / f"dirty_{subset}.tfrecord").is_file()
    ]
    source_splits = ["test", "validate"]
    if include_training:
        source_splits.append("train")
    sources = [
        root / f"sources_{subset}.csv"
        for subset in source_splits
        if (root / f"sources_{subset}.csv").is_file()
    ]
    return records, sources


def archive_collection_state() -> dict[str, Any]:
    try:
        raw = archive_fields.availability()
    except (ImportError, ModuleNotFoundError) as exc:
        return {
            "available": False,
            "valid": False,
            "ready": False,
            "current": False,
            "reasons": [f"multipoint archive provider is unavailable: {exc}"],
            "sample_count": 0,
            "comparison_sample_count": 0,
            "parent_count": 0,
            "fields": {},
            "bands": [],
            "tile_size": TILE_SIZE,
            "manifest_fingerprint": None,
            "collection_fingerprint": None,
        }
    if not isinstance(raw, dict):
        raise TypeError("archive_fields.availability() must return a mapping")
    return dict(raw)


def archive_unavailable_reason(state: dict[str, Any]) -> str | None:
    if (
        state.get("valid")
        and state.get("ready")
        and state.get("complete")
        and state.get("current")
    ):
        return None
    reasons = state.get("reasons")
    if isinstance(reasons, list):
        text = "; ".join(str(reason) for reason in reasons if reason)
        if text:
            return text
    if not state.get("ready"):
        return "multipoint Euclid archive collection is not ready"
    if not state.get("complete"):
        return "multipoint Euclid archive collection is incomplete"
    return "multipoint Euclid archive collection is not current"


def archive_source_summary(state: dict[str, Any]) -> dict[str, Any]:
    summary = state.get("source_summary")
    if isinstance(summary, dict):
        return dict(summary)
    keys = (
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
    return {key: state.get(key) for key in keys if state.get(key) is not None}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=64)
def _sha256_file_identity(
    path: str,
    device: int,
    inode: int,
    size: int,
    mtime_ns: int,
    ctime_ns: int,
) -> str:
    del device, inode, size, mtime_ns, ctime_ns
    return _sha256_file(Path(path))


def _input_file(path: Path, role: str) -> dict[str, Any]:
    stat = path.stat()
    resolved = path.resolve()
    digest = _sha256_file_identity(
        os.fspath(resolved),
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )
    return {
        "role": role,
        "path": os.fspath(resolved),
        "size_bytes": int(stat.st_size),
        "sha256": digest,
    }


def _canonical_fingerprint(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _synthetic_input_state() -> dict[str, Any]:
    records, current_sources = synthetic_paths()
    _, all_sources = synthetic_paths(include_training=True)
    record_files = [_input_file(path, path.stem) for path in records]
    current_source_files = [
        _input_file(path, path.stem) for path in current_sources
    ]
    training_source_files = [
        _input_file(path, path.stem)
        for path in all_sources
        if path not in current_sources
    ]
    identity = {
        "records": [
            {key: row[key] for key in ("role", "size_bytes", "sha256")}
            for row in record_files
        ],
        "current_sources": [
            {key: row[key] for key in ("role", "size_bytes", "sha256")}
            for row in current_source_files
        ],
        "training_sources": [
            {key: row[key] for key in ("role", "size_bytes", "sha256")}
            for row in training_source_files
        ],
    }
    return {
        **identity,
        "records": record_files,
        "current_sources": current_source_files,
        "training_sources": training_source_files,
        "fingerprint": _canonical_fingerprint(identity),
    }


def comparison_input_state(
    archive_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    archive = archive_state or archive_collection_state()
    synthetic = _synthetic_input_state()
    archive_identity = {
        "collection_fingerprint": archive.get("collection_fingerprint"),
    }
    identity = {
        "synthetic_fingerprint": synthetic["fingerprint"],
        "archive": archive_identity,
    }
    return {
        "fingerprint": _canonical_fingerprint(identity),
        "synthetic": synthetic,
        "archive": {
            **archive_identity,
            "ready": archive_unavailable_reason(archive) is None,
            "manifest_fingerprint": archive.get("manifest_fingerprint"),
            "source_summary": archive_source_summary(archive),
        },
    }


_TFRECORD_COUNTS: dict[tuple, int] = {}
_TFRECORD_COUNTS_MAX = 64


def count_tfrecord(path: Path) -> int:
    """Count framed TFRecord entries from their length headers, without a
    TensorFlow dataset pass (memoised on the file's stat)."""
    if not path.is_file():
        return 0
    key = fs_stamp.stat_key(path)
    if key in _TFRECORD_COUNTS:
        return _TFRECORD_COUNTS[key]
    count = _count_tfrecord_frames(path)
    if len(_TFRECORD_COUNTS) >= _TFRECORD_COUNTS_MAX:
        _TFRECORD_COUNTS.clear()
    _TFRECORD_COUNTS[key] = count
    return count


def _count_tfrecord_frames(path: Path) -> int:
    count = 0
    with path.open("rb") as handle:
        while True:
            length_bytes = handle.read(8)
            if not length_bytes:
                break
            if len(length_bytes) != 8:
                raise ValueError(f"truncated TFRecord length in {path}")
            length = int.from_bytes(length_bytes, "little", signed=False)
            handle.seek(4 + length + 4, os.SEEK_CUR)
            count += 1
    return count
