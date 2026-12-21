"""Copying the collection of archive fields from the cluster to this computer.

The copy is complete or it does not happen: everything is fetched and checked in a folder beside the
collection, and the manifest, which makes the fields visible, is moved into place last.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from euclid_polish.io.checksums import file_sha256
from euclid_polish_lab.eval.real_tiles import archive_fields, archive_manifest
from euclid_polish_lab.web import fasrc_config, fasrc_fetcher
from euclid_polish_lab.web.errors import Refused
from euclid_polish_lab.web.jobs import REGISTRY
from euclid_polish_lab.web.remote import ensure_ssh_connected

_JOB_KIND = "archive-fields-sync"
_MANIFEST_MAX_BYTES = 32 * 1024 * 1024
_FIELD_MAX_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class _RemoteCollection:
    """The collection on the cluster, with both of its manifests read."""

    root: str
    manifest_path: str
    manifest_sha256: str
    source_path: str
    source_sha256: str
    manifest: archive_manifest.Manifest
    #: The manifest of the VIS pointings the fields were chosen around.
    source: dict[str, Any]


class _Download:
    """Fetches files into the cache, where none of them may be evicted before the copy is complete."""

    def __init__(self) -> None:
        self._held: set[str] = set()

    def fetch(self, remote_path: str, max_bytes: int) -> Path:
        result = fasrc_fetcher.fetch_one_file(
            remote_path, force=True, max_bytes=max_bytes, protect_paths=self._held)
        if not result.ok or not result.local_path:
            raise RuntimeError(result.error or f"failed to synchronize {remote_path}")
        self._held.add(result.local_path)
        return Path(result.local_path)


def start() -> str:
    """Start the copy as a job and return its id; :class:`Refused` (409) while one runs."""
    job, started = REGISTRY.spawn_exclusive(
        "archive fields: synchronize multipoint collection", synchronize, kind=_JOB_KIND)
    if not started:
        raise Refused("archive sync is already running", 409)
    return job.job_id


def synchronize(cap) -> dict[str, Any]:
    """Copy the collection and return what is available now."""
    total = archive_manifest.SAMPLE_COUNT + 2
    cap.tick(0, total, "connecting to FASRC")
    ensure_ssh_connected()
    download = _Download()
    remote = _read_remote(download)
    root = archive_fields.collection_root()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sync-", dir=root) as temporary:
        staging = Path(temporary)
        samples = _stage_fields(cap, download, remote, staging / "cutouts", root / "cutouts")
        _stage_manifests(remote, samples, staging)
        _install(staging, root / "cutouts")

    state = archive_fields.availability()
    if not state.get("ready"):
        reasons = "; ".join(str(item) for item in state.get("reasons") or [])
        raise RuntimeError(f"synchronized archive collection is not ready: {reasons}")
    cap.tick(total, total, "multipoint archive collection ready")
    cap.write(f"synchronized {state['sample_count']} four-band fields from "
              f"{state['parent_count']} independent pointings\n")
    return state


def _read_remote(download: _Download) -> _RemoteCollection:
    sky = f"{fasrc_config.load().data_dir.rstrip('/')}/euclid_sky"
    root = f"{sky}/{archive_fields.ARCHIVE_FIELDS_SUBDIR}"
    manifest_path = f"{root}/{archive_fields.ARCHIVE_FIELDS_MANIFEST}"
    source_path = f"{sky}/vis_noise_samples/vis_noise_sampling_manifest.json"
    cached_manifest = download.fetch(manifest_path, _MANIFEST_MAX_BYTES)
    cached_source = download.fetch(source_path, _MANIFEST_MAX_BYTES)
    manifest = archive_manifest.read_manifest(cached_manifest)
    source_sha256 = file_sha256(cached_source)
    if source_sha256 != manifest.plan.source_manifest_sha256:
        raise RuntimeError("archive collection was built from a different VIS-pointing manifest")
    try:
        source = json.loads(cached_source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("remote VIS source manifest is unreadable") from exc
    if (not isinstance(source, dict) or source.get("kind") != "euclid_vis_noise_sampling"
            or source.get("version") != 1):
        raise RuntimeError("remote VIS source manifest has an unsupported schema")
    return _RemoteCollection(root, manifest_path, file_sha256(cached_manifest), source_path, source_sha256,
                             manifest, source)


def _stage_fields(cap, download: _Download, remote: _RemoteCollection, staging: Path,
                  final: Path) -> list[dict[str, Any]]:
    """Fetch and check every field into ``staging``; returns their records with the paths in ``final``."""
    staging.mkdir()
    checksums = {field.sample_id: field.bundle_sha256 for field in remote.manifest.fields}
    samples = []
    for count, sample in enumerate(remote.manifest.payload["samples"], start=1):
        sample_id = int(sample["sample_id"])
        if sample_id not in checksums:
            raise RuntimeError(f"archive sample {sample_id} is not complete")
        cached = download.fetch(remote_sample_path(sample, remote.root), _FIELD_MAX_BYTES)
        if file_sha256(cached) != checksums[sample_id]:
            raise RuntimeError(f"archive sample {sample_id} failed its SHA256 check")
        name = f"field_{sample_id:04d}.fits"
        _link_or_copy(cached, staging / name)
        samples.append({**sample, "status": "cached", "output_path": str((final / name).resolve()),
                        "error": None})
        cap.tick(count, archive_manifest.SAMPLE_COUNT + 2,
                 f"archive field {count}/{archive_manifest.SAMPLE_COUNT}")
    return samples


def remote_sample_path(sample: dict[str, Any], remote_root: str) -> str:
    """The file of a sample on the cluster; a manifest cannot name one outside the collection."""
    sample_id = int(sample.get("sample_id", -1))
    expected = f"{remote_root.rstrip('/')}/cutouts/field_{sample_id:04d}.fits"
    if (str(sample.get("output_path") or "").strip() or expected) != expected:
        raise RuntimeError(f"archive sample {sample_id} path is outside the expected collection")
    return expected


def _link_or_copy(cached: Path, destination: Path) -> None:
    try:
        os.link(cached, destination)
    except OSError:  # the cache is on another disk
        shutil.copy2(cached, destination)


def _stage_manifests(remote: _RemoteCollection, samples: list[dict[str, Any]], staging: Path) -> None:
    """Write both manifests with a note of where they come from. The identity of the collection must not
    depend on where its files are."""
    payload = {**remote.manifest.payload, "samples": samples, "sync": {
        "remote_manifest": remote.manifest_path,
        "remote_manifest_sha256": remote.manifest_sha256,
        "source_manifest": remote.source_path,
        "source_manifest_sha256": remote.source_sha256,
        "completed_samples": len(samples),
    }}
    if archive_manifest.compute_collection_fingerprint(payload) != remote.manifest.collection_fingerprint:
        raise RuntimeError("local archive relocation changed collection identity")
    manifest = staging / archive_fields.ARCHIVE_FIELDS_MANIFEST
    _write_json(manifest, payload)
    archive_manifest.read_manifest(manifest)
    _write_json(staging / archive_fields.source_manifest_path().name, {**remote.source, "sync": {
        "remote_manifest": remote.source_path,
        "remote_manifest_sha256": remote.source_sha256,
    }})


def _install(staging: Path, cutouts: Path) -> None:
    cutouts.mkdir(exist_ok=True)
    for field in sorted((staging / "cutouts").iterdir()):
        os.replace(field, cutouts / field.name)
    source = archive_fields.source_manifest_path()
    source.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging / source.name, source)
    os.replace(staging / archive_fields.ARCHIVE_FIELDS_MANIFEST, archive_fields.manifest_path())


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
