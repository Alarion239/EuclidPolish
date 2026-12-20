"""The manifest of the archive fields: its rules, and one typed record per downloaded sample.

``scripts/fasrc_download_euclid_sky_cutouts.py`` writes the manifest on FASRC, and the console copies
it here with the image files. Every reader goes through :func:`read_manifest`, which checks all of it.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from euclid_polish.config import Config

MANIFEST_KIND = "euclid_archive_fields"
MANIFEST_VERSION = 1
TILE_SIZE = 256
SOURCE_SAMPLE_COUNT = 44
POSITIONS_PER_PARENT = 5
SAMPLE_COUNT = SOURCE_SAMPLE_COUNT * POSITIONS_PER_PARENT
BAND_NAMES: tuple[str, ...] = tuple(Config.LR_INPUT_BAND_NAMES)
_Q1_FIELDS = frozenset({"EDF-N", "EDF-S", "EDF-F"})
_COMPLETE_STATUSES = frozenset({"written", "cached", "complete", "completed"})
_ALLOWED_STATUSES = _COMPLETE_STATUSES | frozenset({"planned", "failed"})
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_FINGERPRINT_OMIT = frozenset({
    "created_at", "output_path", "status", "error", "collection_fingerprint",
})


class ArchiveFieldError(ValueError):
    """The archive-field manifest or one of its FITS bundles is invalid."""


@dataclass(frozen=True)
class ArchiveField:
    """One downloaded four-band sample.

    ``field`` is the name that the manifest holds. Early manifests swapped EDF-F and EDF-S, so
    :func:`.archive_fields.position_field` gives the name to show.
    """

    sample_id: int
    source_sample_id: int
    parent_id: str
    field: str
    ra: float
    dec: float
    source_release: str
    source_plan_fingerprint: str
    position_index: int
    position_name: str
    path: Path
    bundle_sha256: str


@dataclass(frozen=True)
class Plan:
    """The pointings a collection was made from, and the plan that every sample must name."""

    source_release: str
    source_manifest_sha256: str
    source_fingerprint: str
    fingerprint: str


@dataclass(frozen=True)
class Manifest:
    """A checked manifest: ``payload`` is the JSON object, ``fields`` its downloaded samples in order."""

    payload: dict[str, Any]
    plan: Plan
    collection_fingerprint: str
    planned_samples: int
    fields: tuple[ArchiveField, ...]


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes; :class:`ArchiveFieldError` when it cannot be read."""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise ArchiveFieldError(f"cannot read {path}: {exc}") from exc
    return digest.hexdigest()


def is_sha256(text: str) -> bool:
    """Whether a text is a SHA-256 in lower case."""
    return _SHA256.fullmatch(text) is not None


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_plan_fingerprint(plan: Mapping[str, Any]) -> str:
    """Canonical acquisition-plan fingerprint shared with the generator."""
    return _canonical_sha256(dict(plan))


def _fingerprint_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _fingerprint_value(item)
            for key, item in value.items()
            if key not in _FINGERPRINT_OMIT
        }
    if isinstance(value, (list, tuple)):
        return [_fingerprint_value(item) for item in value]
    return value


def compute_collection_fingerprint(manifest: Mapping[str, Any]) -> str:
    """Fingerprint successful sample identity/provenance, not file locations.

    Retry timestamps, status wording, errors, and remote/local paths are
    intentionally excluded.  A synchronized collection therefore retains the
    same identity after relocation, while any science-bearing metadata change
    invalidates it.
    """
    raw_samples = manifest.get("samples")
    samples = raw_samples if isinstance(raw_samples, list) else []
    completed = [
        sample for sample in samples
        if isinstance(sample, Mapping)
        and str(sample.get("status") or "").lower() in _COMPLETE_STATUSES
    ]
    try:
        completed.sort(key=lambda sample: int(sample["sample_id"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ArchiveFieldError("archive samples have invalid sample_id values") from exc
    core = {
        key: manifest[key]
        for key in (
            "version", "kind", "source_release", "source", "plan",
            "plan_fingerprint",
        )
        if key in manifest
    }
    core["samples"] = completed
    try:
        return _canonical_sha256(_fingerprint_value(core))
    except (TypeError, ValueError) as exc:
        raise ArchiveFieldError("archive manifest is not canonically serializable") from exc


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ArchiveFieldError(f"{label} must be an object")
    return value


def _require_sha(value: Any, label: str) -> str:
    fingerprint = str(value or "").strip().lower()
    if not is_sha256(fingerprint):
        raise ArchiveFieldError(f"{label} must be a lowercase SHA256 fingerprint")
    return fingerprint


def _require_int(value: Any, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int:
        raise ArchiveFieldError(f"{label} must be an integer")
    result = int(value)
    if result < minimum:
        raise ArchiveFieldError(f"{label} must be an integer >= {minimum}")
    return result


def _require_coordinate(value: Any, label: str, *, dec: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ArchiveFieldError(f"{label} must be finite") from exc
    if not math.isfinite(result):
        raise ArchiveFieldError(f"{label} must be finite")
    if dec and not -90.0 <= result <= 90.0:
        raise ArchiveFieldError(f"{label} must be within [-90, 90]")
    if not dec and not 0.0 <= result < 360.0:
        raise ArchiveFieldError(f"{label} must be within [0, 360)")
    return result


@dataclass(frozen=True)
class _Sample:
    """Where one sample of the plan lies, and its field once it is downloaded."""

    source_sample_id: int
    parent_id: str
    field: ArchiveField | None


def _read_plan(manifest: Mapping[str, Any]) -> Plan:
    """Check the source and the acquisition plan against each other and their fingerprints."""
    if manifest.get("kind") != MANIFEST_KIND:
        raise ArchiveFieldError(f"manifest kind must be {MANIFEST_KIND!r}")
    if type(manifest.get("version")) is not int or manifest["version"] != MANIFEST_VERSION:
        raise ArchiveFieldError(f"archive manifest version must be {MANIFEST_VERSION}")

    source_release = str(manifest.get("source_release") or "").strip()
    if not source_release:
        raise ArchiveFieldError("manifest has no source_release")
    source = _require_mapping(manifest.get("source"), "source")
    plan = _require_mapping(manifest.get("plan"), "plan")
    if source.get("manifest_kind") != "euclid_vis_noise_sampling":
        raise ArchiveFieldError("source manifest kind must be euclid_vis_noise_sampling")
    if type(source.get("manifest_version")) is not int or source["manifest_version"] != 1:
        raise ArchiveFieldError("source manifest version must be 1")
    source_manifest_sha = _require_sha(
        source.get("manifest_sha256"), "source.manifest_sha256",
    )
    source_plan = _require_sha(
        source.get("plan_fingerprint"), "source.plan_fingerprint",
    )
    if str(plan.get("source_release") or "") != source_release:
        raise ArchiveFieldError("plan source_release disagrees with manifest")
    if _require_sha(
        plan.get("source_manifest_sha256"), "plan.source_manifest_sha256",
    ) != source_manifest_sha:
        raise ArchiveFieldError("source manifest fingerprint disagrees between source and plan")
    if _require_sha(
        plan.get("source_plan_fingerprint"), "plan.source_plan_fingerprint",
    ) != source_plan:
        raise ArchiveFieldError("source plan fingerprint disagrees between source and plan")
    if list(plan.get("bands") or []) != list(BAND_NAMES):
        raise ArchiveFieldError(f"plan bands must be {list(BAND_NAMES)!r}")
    if _require_int(
        plan.get("cutout_size_vis_pixels"), "plan.cutout_size_vis_pixels", minimum=1,
    ) != TILE_SIZE:
        raise ArchiveFieldError(f"archive cutout size must be {TILE_SIZE}")
    source_count = _require_int(
        plan.get("source_sample_count"), "plan.source_sample_count", minimum=1,
    )
    positions = _require_int(
        plan.get("positions_per_parent"), "plan.positions_per_parent", minimum=1,
    )
    if source_count != SOURCE_SAMPLE_COUNT or positions != POSITIONS_PER_PARENT:
        raise ArchiveFieldError(
            f"archive plan must contain {SOURCE_SAMPLE_COUNT} source pointings "
            f"and {POSITIONS_PER_PARENT} positions per pointing"
        )
    recorded_plan_fingerprint = _require_sha(
        manifest.get("plan_fingerprint"), "plan_fingerprint",
    )
    if recorded_plan_fingerprint != compute_plan_fingerprint(plan):
        raise ArchiveFieldError("plan_fingerprint does not match the acquisition plan")
    return Plan(source_release, source_manifest_sha, source_plan, recorded_plan_fingerprint)


def _read_sample(sample: Mapping[str, Any], sample_id: int, plan: Plan, root: Path) -> _Sample:
    """Check one sample against its position in the plan; a downloaded one also gives its field."""
    label = f"sample {sample_id}"
    source_sample_id = _require_int(sample.get("source_sample_id"), f"{label} source_sample_id")
    if source_sample_id >= SOURCE_SAMPLE_COUNT:
        raise ArchiveFieldError(f"{label} source_sample_id is out of range")
    position_index = _require_int(sample.get("position_index"), f"{label} position_index")
    if position_index >= POSITIONS_PER_PARENT:
        raise ArchiveFieldError(f"{label} position_index is out of range")
    position_name = str(sample.get("position_name") or "")
    if not position_name.strip():
        raise ArchiveFieldError(f"{label} has no position_name")
    if sample_id != source_sample_id * POSITIONS_PER_PARENT + position_index:
        raise ArchiveFieldError(f"{label} identity does not match its position")
    parent_id = str(sample.get("parent_id") or "").strip()
    if not parent_id:
        raise ArchiveFieldError(f"{label} has no parent_id")
    field = str(sample.get("field") or "")
    if field not in _Q1_FIELDS:
        raise ArchiveFieldError(f"{label} has unknown field {field!r}")
    ra = _require_coordinate(sample.get("ra"), f"{label} ra")
    dec = _require_coordinate(sample.get("dec"), f"{label} dec", dec=True)
    if str(sample.get("source_release") or "") != plan.source_release:
        raise ArchiveFieldError(f"{label} source_release disagrees")
    source_plan = _require_sha(sample.get("source_plan_fingerprint"), f"{label} source_plan_fingerprint")
    if source_plan != plan.source_fingerprint:
        raise ArchiveFieldError(f"{label} source plan disagrees")
    if _require_sha(sample.get("plan_fingerprint"), f"{label} plan_fingerprint") != plan.fingerprint:
        raise ArchiveFieldError(f"{label} archive plan disagrees")
    status = str(sample.get("status") or "").lower()
    if status not in _ALLOWED_STATUSES:
        raise ArchiveFieldError(f"{label} has invalid status {status!r}")
    if status not in _COMPLETE_STATUSES:
        return _Sample(source_sample_id, parent_id, None)
    name = f"field_{sample_id:04d}.fits"
    return _Sample(source_sample_id, parent_id, ArchiveField(
        sample_id=sample_id, source_sample_id=source_sample_id, parent_id=parent_id, field=field,
        ra=ra, dec=dec, source_release=plan.source_release, source_plan_fingerprint=source_plan,
        position_index=position_index, position_name=position_name,
        # The manifest names the folder of the remote host; the file here lies beside the manifest.
        path=root / "cutouts" / name, bundle_sha256=_read_bundle(sample, label, name)))


def _read_bundle(sample: Mapping[str, Any], label: str, name: str) -> str:
    """Check the file name and band shapes of a downloaded sample; returns its checksum."""
    if Path(str(sample.get("output_path") or "")).name != name:
        raise ArchiveFieldError(f"{label} output_path must end in {name}")
    checksum = _require_sha(sample.get("bundle_sha256"), f"{label} bundle_sha256")
    bands = _require_mapping(sample.get("bands"), f"{label} bands")
    if set(bands) != set(BAND_NAMES):
        raise ArchiveFieldError(f"{label} must describe exactly {list(BAND_NAMES)!r}")
    for band_name in BAND_NAMES:
        band = _require_mapping(bands[band_name], f"{label} {band_name}")
        try:
            shape = tuple(int(side) for side in band["shape"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ArchiveFieldError(f"{label} {band_name} has no valid shape") from exc
        if shape != (TILE_SIZE, TILE_SIZE):
            raise ArchiveFieldError(f"{label} {band_name} shape must be {TILE_SIZE}x{TILE_SIZE}")
    return checksum


def _read_samples(payload: Mapping[str, Any], plan: Plan, root: Path) -> tuple[ArchiveField, ...]:
    """Check that every pointing gives all its positions; returns the downloaded samples in order."""
    samples = payload.get("samples")
    if not isinstance(samples, list):
        raise ArchiveFieldError("manifest samples must be a list")
    if len(samples) != SAMPLE_COUNT:
        raise ArchiveFieldError("sample count does not match source_sample_count * positions_per_parent")
    found: dict[int, _Sample] = {}
    parents: dict[int, str] = {}
    for offset, raw_sample in enumerate(samples):
        record = _require_mapping(raw_sample, f"samples[{offset}]")
        sample_id = _require_int(record.get("sample_id"), f"samples[{offset}].sample_id")
        if sample_id in found:
            raise ArchiveFieldError(f"duplicate sample_id {sample_id}")
        sample = found[sample_id] = _read_sample(record, sample_id, plan, root)
        if parents.setdefault(sample.source_sample_id, sample.parent_id) != sample.parent_id:
            raise ArchiveFieldError(f"source pointing {sample.source_sample_id} maps to multiple parents")
    if set(found) != set(range(len(samples))):
        raise ArchiveFieldError("sample_id values must be contiguous from zero")
    positions = Counter(sample.source_sample_id for sample in found.values())
    if positions != dict.fromkeys(range(SOURCE_SAMPLE_COUNT), POSITIONS_PER_PARENT):
        raise ArchiveFieldError("each source pointing must contribute exactly "
                                f"{POSITIONS_PER_PARENT} positions")
    if len(set(parents.values())) != SOURCE_SAMPLE_COUNT:
        raise ArchiveFieldError("source pointings must use independent parent mosaics")
    return tuple(sample.field for _, sample in sorted(found.items()) if sample.field is not None)


def read_manifest(path: Path) -> Manifest:
    """Read a manifest and check every rule; :class:`ArchiveFieldError` names the first one broken."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ArchiveFieldError(f"archive manifest is unavailable: {path}") from exc
    except ValueError as exc:
        raise ArchiveFieldError(f"archive manifest is invalid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ArchiveFieldError("archive manifest must be a JSON object")
    plan = _read_plan(payload)
    fields = _read_samples(payload, plan, path.parent)
    fingerprint = _require_sha(payload.get("collection_fingerprint"), "collection_fingerprint")
    if fingerprint != compute_collection_fingerprint(payload):
        raise ArchiveFieldError("collection_fingerprint does not match the manifest")
    return Manifest(payload, plan, fingerprint, len(payload["samples"]), fields)
