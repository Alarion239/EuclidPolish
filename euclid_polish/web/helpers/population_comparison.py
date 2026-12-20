"""Cached real-Euclid versus synthetic-sky population diagnostics.

The expensive image pass is deliberately streaming: one 256-pixel field is
loaded, sampled, Fourier-transformed, and released before the next field.  The
result is a small JSON artifact consumed by the React comparison page.
"""
from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from euclid_polish.eval.real_tiles import archive_fields
from euclid_polish.image.tfio import deserialize_image
from euclid_polish.population.fields.comparison import field_comparison
from euclid_polish.population.fields.detections import DetectionAccumulator, detection_payload
from euclid_polish.population.fields.geometry import (
    ANALYSIS_SIZE,
    FIELD_AREA_ARCMIN2,
    PIXEL_SCALE_ARCSEC,
    TILE_SIZE,
    normalized_field,
)
from euclid_polish.population.fields.measurements import FieldMeasurements
from euclid_polish.sky.generation.source_catalog import (
    read_sources,
)
from euclid_polish.sky.observation.calibration_release import (
    population_dir,
)
from euclid_polish.web.helpers.comparison_inputs import (
    archive_collection_state,
    archive_source_summary,
    archive_unavailable_reason,
    comparison_input_state,
    count_tfrecord,
    synthetic_paths,
)
from euclid_polish.web.helpers.paths import _sky_records_local_dir
from euclid_polish.web.helpers.synthetic_census import population_variants, source_field_count

# 12: the real reference leaves out the star-avoiding archive centre tiles.
VERSION = 12


def cache_dir() -> Path:
    """Q1: ``population_comparison``; DR1 calibration runs: its ``dr1`` folder."""
    return population_dir()


def comparison_path() -> Path:
    return cache_dir() / "comparison.json"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open() as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def read_comparison() -> dict[str, Any] | None:
    payload = _read_json(comparison_path())
    return payload if payload and payload.get("version") == VERSION else None


def read_previous_comparison() -> dict[str, Any] | None:
    """The cache built at an older schema (read-only), or None. It keeps the
    last measured statistics visible behind a stale badge until a rebuild;
    a payload without its field statistics is not shown."""
    payload = _read_json(comparison_path())
    if not payload or payload.get("version") == VERSION:
        return None
    return payload if isinstance(payload.get("fields"), dict) else None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    os.replace(temporary, path)


def _comparison_cache_state(inputs: dict[str, Any]) -> dict[str, Any]:
    cached = _read_json(comparison_path())
    cached_fingerprint = (
        cached.get("provenance", {}).get("input_fingerprint")
        if isinstance(cached, dict) else None
    )
    schema_current = bool(cached and cached.get("version") == VERSION)
    archive_ready = bool(
        inputs["archive"].get("ready")
        and inputs["archive"].get("collection_fingerprint")
    )
    fresh = bool(
        schema_current
        and archive_ready
        and cached_fingerprint == inputs["fingerprint"]
    )
    if cached is None:
        reason = "comparison cache has not been built"
    elif not schema_current:
        reason = "comparison cache uses an older schema"
    elif not archive_ready:
        reason = "multipoint Euclid archive collection is unavailable"
    elif cached_fingerprint != inputs["fingerprint"]:
        reason = "comparison inputs changed"
    else:
        reason = None
    return {
        "present": cached is not None,
        "schema_current": schema_current,
        "fresh": fresh,
        "reason": reason,
        "cached_input_fingerprint": cached_fingerprint,
        "current_input_fingerprint": inputs["fingerprint"],
    }


def availability() -> dict[str, Any]:
    records, source_csvs = synthetic_paths()
    _, source_csvs_with_training = synthetic_paths(include_training=True)
    archive = archive_collection_state()
    inputs = comparison_input_state(archive)
    synthetic_fields = sum(count_tfrecord(path) for path in records)
    population_fields = source_field_count(source_csvs)
    population_fields_with_training = source_field_count(
        source_csvs_with_training
    )
    real_fields = int(archive.get("sample_count") or 0)
    # The statistics compare the offset tiles only (iter_comparison_fields:
    # the centre tiles avoid bright stars), so the chips and the lanes count
    # those; ``fields`` stays every stored sample.
    compared_fields = int(archive.get("comparison_sample_count") or real_fields)
    parent_count = int(archive.get("parent_count") or 0)
    return {
        "synthetic": {
            "fields": synthetic_fields,
            "area_arcmin2": synthetic_fields * FIELD_AREA_ARCMIN2,
            "population_fields": population_fields,
            "population_area_arcmin2": population_fields * FIELD_AREA_ARCMIN2,
            "population_fields_with_training": population_fields_with_training,
            "population_area_arcmin2_with_training": (
                population_fields_with_training * FIELD_AREA_ARCMIN2
            ),
            "record_files": len(records),
            "source_catalogs": len(source_csvs_with_training),
            "input_fingerprint": inputs["synthetic"]["fingerprint"],
            "train_source_catalog": (
                Path(_sky_records_local_dir()) / "sources_train.csv"
            ).is_file(),
        },
        "real": {
            "fields": real_fields,
            "compared_fields": compared_fields,
            "area_arcmin2": real_fields * FIELD_AREA_ARCMIN2,
            "independent_parents": parent_count,
            "available": bool(archive.get("available")),
            "valid": bool(archive.get("valid")),
            "ready": archive_unavailable_reason(archive) is None,
            "collection_ready": bool(archive.get("ready")),
            "complete": bool(archive.get("complete")),
            "current": bool(archive.get("current")),
            "unavailable_reason": archive_unavailable_reason(archive),
            "collection_fingerprint": archive.get("collection_fingerprint"),
            "manifest_fingerprint": archive.get("manifest_fingerprint"),
            "source_summary": archive_source_summary(archive),
        },
        "field_area_arcmin2": FIELD_AREA_ARCMIN2,
        "input_fingerprint": inputs["fingerprint"],
        "comparison_cache": _comparison_cache_state(inputs),
    }


def _synthetic_fields(paths: Iterable[Path]) -> Iterator[np.ndarray]:
    for path in paths:
        for raw in tf.data.TFRecordDataset([str(path)]):
            yield np.asarray(deserialize_image(raw).data, dtype=np.float32)


def _archive_fields(collection: archive_fields.Collection) -> Iterator[tuple[np.ndarray, dict[str, Any]]]:
    """The pixels and the provenance of every field that may be compared."""
    for field in collection.comparison_fields:
        metadata = dataclasses.asdict(field)
        del metadata["path"]
        yield collection.load(field), metadata


def refresh_population_comparison() -> dict[str, Any] | None:
    """Refresh source-population statistics without rereading image fields."""
    payload = read_comparison()
    if payload is None:
        return None
    previous_inputs = payload.get("provenance", {}).get("inputs")
    current_inputs = comparison_input_state()
    if isinstance(previous_inputs, dict):
        previous_synthetic = previous_inputs.get("synthetic", {})
        current_synthetic = current_inputs.get("synthetic", {})
        field_identity_unchanged = (
            previous_inputs.get("archive", {}).get("collection_fingerprint")
            == current_inputs.get("archive", {}).get("collection_fingerprint")
            and previous_synthetic.get("records") == current_synthetic.get("records")
            and previous_synthetic.get("current_sources")
            == current_synthetic.get("current_sources")
        )
        if not field_identity_unchanged:
            raise RuntimeError(
                "image fields or current source catalogs changed; rebuild the full "
                "population comparison"
            )
    synthetic_field_count = int(
        payload.get("samples", {}).get("synthetic", {}).get("fields", 0)
    )
    population, population_with_training = population_variants(
        synthetic_field_count,
    )
    payload["population"] = population
    payload["population_with_training"] = population_with_training
    provenance = dict(payload.get("provenance") or {})
    provenance.update({
        "input_fingerprint": current_inputs["fingerprint"],
        "inputs": current_inputs,
        "population_refreshed_at": datetime.now(UTC).isoformat(),
    })
    payload["provenance"] = provenance
    _write_json(comparison_path(), payload)
    return population


def build_comparison(
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    records, _ = synthetic_paths()
    archive_state = archive_collection_state()
    synthetic_count = sum(count_tfrecord(path) for path in records)
    if not records:
        raise FileNotFoundError("no local dirty test/validate TFRecords")
    unavailable = archive_unavailable_reason(archive_state)
    if unavailable is not None:
        raise FileNotFoundError(
            f"multipoint Euclid archive collection unavailable: {unavailable}"
        )
    if not archive_state.get("collection_fingerprint"):
        raise FileNotFoundError(
            "multipoint Euclid archive collection has no collection fingerprint"
        )
    real_count = int(archive_state.get("sample_count") or 0)
    if real_count <= 0:
        raise FileNotFoundError(
            "multipoint Euclid archive collection has no completed samples"
        )
    collection = archive_fields.load_collection()
    inputs_before = comparison_input_state(archive_state)

    total = synthetic_count + real_count
    done = 0
    synthetic_acc = FieldMeasurements()
    synthetic_detection = DetectionAccumulator()
    for record_path in records:
        source_path = record_path.with_name(
            record_path.name
            .replace("dirty_", "sources_")
            .replace(".tfrecord", ".csv")
        )
        truth_by_field = read_sources(str(source_path))
        for field_index, field in enumerate(_synthetic_fields([record_path])):
            normalized = normalized_field(field)
            synthetic_id = f"{record_path.stem}:{field_index}"
            synthetic_acc.add(
                normalized,
                parent_id=synthetic_id,
                sample_id=synthetic_id,
            )
            synthetic_detection.add(
                normalized[..., 0],
                truth_by_field.get(field_index, []),
            )
            done += 1
            if progress:
                progress(done, total, "synthetic LR fields + VIS detections")

    real_acc = FieldMeasurements()
    real_detection = DetectionAccumulator()
    real_sample_metadata: list[dict[str, Any]] = []
    for field, metadata in _archive_fields(collection):
        normalized = normalized_field(field)
        real_acc.add(
            normalized,
            parent_id=metadata["parent_id"],
            sample_id=metadata["sample_id"],
        )
        real_detection.add(normalized[..., 0])
        real_sample_metadata.append(metadata)
        done += 1
        if progress:
            progress(done, total, "multipoint Euclid LR fields + VIS detections")
    if real_acc.count != real_count:
        raise RuntimeError(
            "multipoint archive yielded "
            f"{real_acc.count} samples; manifest reports {real_count}"
        )

    detections = detection_payload(synthetic_detection, real_detection)
    fields = field_comparison(synthetic_acc, real_acc)
    fields["source_detection"] = detections

    population, population_with_training = population_variants(
        synthetic_acc.count,
    )
    inputs_after = comparison_input_state()
    if inputs_after["fingerprint"] != inputs_before["fingerprint"]:
        raise RuntimeError(
            "comparison inputs changed while statistics were being built; retry"
        )
    payload = {
        "version": VERSION,
        "provenance": {
            "generated_at": datetime.now(UTC).isoformat(),
            "input_fingerprint": inputs_before["fingerprint"],
            "inputs": inputs_before,
        },
        "geometry": {
            "tile_size": TILE_SIZE,
            "analysis_size": ANALYSIS_SIZE,
            "pixel_scale_arcsec": PIXEL_SCALE_ARCSEC,
            "field_area_arcmin2": FIELD_AREA_ARCMIN2,
        },
        "samples": {
            "synthetic": {
                "fields": synthetic_acc.count,
                "area_arcmin2": synthetic_acc.count * FIELD_AREA_ARCMIN2,
                "splits": ["test", "validate"],
                "independent_parents": synthetic_acc.independent_parent_count,
            },
            "real": {
                "fields": real_acc.count,
                "area_arcmin2": real_acc.count * FIELD_AREA_ARCMIN2,
                "independent_parents": real_acc.independent_parent_count,
                "parent_ids": sorted(real_acc.parent_sample_counts),
                "parent_sample_counts": real_acc.parent_sample_counts,
                "archive_collection_fingerprint": archive_state[
                    "collection_fingerprint"
                ],
                "archive_manifest_fingerprint": archive_state.get(
                    "manifest_fingerprint"
                ),
                "source_summary": archive_source_summary(archive_state),
                "samples": real_sample_metadata,
            },
        },
        "fields": fields,
        "population": population,
        "population_with_training": population_with_training,
    }
    _write_json(comparison_path(), payload)
    return payload
