"""The comparison of synthetic fields with Euclid fields: its cache, its state and its build.

A build reads one 256-pixel field at a time, measures it and drops its pixels. The result is a small JSON
file that the field-statistics page draws.
"""
from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from euclid_polish.image.tfio import deserialize_image
from euclid_polish.io.tolerant import read_json
from euclid_polish.sky.generation.source_catalog import read_sources
from euclid_polish_lab.eval.real_tiles import archive_fields
from euclid_polish_lab.io.atomic import write_text
from euclid_polish_lab.population.fields.comparison import field_comparison
from euclid_polish_lab.population.fields.detections import DetectionAccumulator, detection_payload
from euclid_polish_lab.population.fields.geometry import (
    ANALYSIS_SIZE,
    FIELD_AREA_ARCMIN2,
    PIXEL_SCALE_ARCSEC,
    TILE_SIZE,
    normalized_field,
)
from euclid_polish_lab.population.fields.measurements import FieldMeasurements
from euclid_polish_lab.sky.observation.calibration_release import population_dir
from euclid_polish_lab.web.helpers.comparison_inputs import (
    archive_source_summary,
    archive_unavailable_reason,
    comparison_input_state,
    field_count,
    record_files,
    source_catalogs,
)
from euclid_polish_lab.web.helpers.synthetic_census import population_variants, source_field_count

# 12: the real reference leaves out the star-avoiding archive center tiles.
VERSION = 12


def comparison_path() -> Path:
    """The cached comparison of the active calibration release."""
    return population_dir() / "comparison.json"


def read_comparison() -> dict[str, Any] | None:
    """The cached comparison, or ``None`` when there is none of the present version."""
    payload = read_json(comparison_path())
    return payload if payload and payload.get("version") == VERSION else None


def read_previous_comparison() -> dict[str, Any] | None:
    """The cache of an older version when it has field statistics, else ``None``.

    The page shows it with a stale badge until somebody builds the present one.
    """
    payload = read_json(comparison_path())
    if not payload or payload.get("version") == VERSION:
        return None
    return payload if isinstance(payload.get("fields"), dict) else None


def availability() -> dict[str, Any]:
    """What a build could read now, and whether the cached comparison still matches it."""
    records, catalogs = record_files(), source_catalogs()
    all_catalogs = source_catalogs(include_training=True)
    archive = archive_fields.availability()
    inputs = comparison_input_state(archive)
    synthetic_fields = sum(field_count(path) for path in records)
    population_fields = source_field_count(catalogs)
    population_fields_with_training = source_field_count(all_catalogs)
    real_fields = int(archive.get("sample_count") or 0)
    unavailable = archive_unavailable_reason(archive)
    return {
        "synthetic": {
            "fields": synthetic_fields,
            "area_arcmin2": synthetic_fields * FIELD_AREA_ARCMIN2,
            "population_fields": population_fields,
            "population_area_arcmin2": population_fields * FIELD_AREA_ARCMIN2,
            "population_fields_with_training": population_fields_with_training,
            "population_area_arcmin2_with_training": population_fields_with_training * FIELD_AREA_ARCMIN2,
            "record_files": len(records),
            "source_catalogs": len(all_catalogs),
            "input_fingerprint": inputs["synthetic"]["fingerprint"],
            "train_source_catalog": len(all_catalogs) > len(catalogs),
        },
        "real": {
            "fields": real_fields,
            # The center tiles avoid bright stars, so the statistics use the offset tiles only.
            "compared_fields": int(archive.get("comparison_sample_count") or real_fields),
            "area_arcmin2": real_fields * FIELD_AREA_ARCMIN2,
            "independent_parents": int(archive.get("parent_count") or 0),
            "available": bool(archive.get("available")),
            "valid": bool(archive.get("valid")),
            "ready": unavailable is None,
            "collection_ready": bool(archive.get("ready")),
            "complete": bool(archive.get("complete")),
            "current": bool(archive.get("current")),
            "unavailable_reason": unavailable,
            "collection_fingerprint": archive.get("collection_fingerprint"),
            "manifest_fingerprint": archive.get("manifest_fingerprint"),
            "source_summary": archive_source_summary(archive),
        },
        "field_area_arcmin2": FIELD_AREA_ARCMIN2,
        "input_fingerprint": inputs["fingerprint"],
        "comparison_cache": _comparison_cache_state(inputs),
    }


def refresh_population_comparison() -> dict[str, Any] | None:
    """Count the synthetic sources again in the cached comparison, without reading the fields.

    Returns
    -------
    dict or None
        The new census of the test and validation sources; ``None`` without a cached comparison.
    """
    payload = read_comparison()
    if payload is None:
        return None
    inputs = comparison_input_state()
    provenance = dict(payload.get("provenance") or {})
    previous = provenance.get("inputs")
    if isinstance(previous, dict) and _measured_inputs(previous) != _measured_inputs(inputs):
        raise RuntimeError(
            "image fields or current source catalogs changed; rebuild the full "
            "population comparison"
        )
    fields = int(payload.get("samples", {}).get("synthetic", {}).get("fields", 0))
    payload["population"], payload["population_with_training"] = population_variants(fields)
    payload["provenance"] = provenance | {
        "input_fingerprint": inputs["fingerprint"],
        "inputs": inputs,
        "population_refreshed_at": datetime.now(UTC).isoformat(),
    }
    _write_comparison(payload)
    return payload["population"]


def build_comparison(progress: Callable[[int, int, str], None] | None = None) -> dict[str, Any]:
    """Measure every local synthetic field and every comparable Euclid field, and cache the result.

    Parameters
    ----------
    progress : callable, optional
        Told after each field: fields done, fields in all, and what is measured.

    Returns
    -------
    dict
        The payload of the field-statistics page, as written to :func:`comparison_path`.
    """
    records = record_files()
    if not records:
        raise FileNotFoundError("no local dirty test/validate TFRecords")
    archive = archive_fields.availability()
    expected = _comparable_field_count(archive)
    inputs = comparison_input_state(archive)
    done, total = 0, sum(field_count(path) for path in records) + expected

    def step(label: str) -> None:
        nonlocal done
        done += 1
        if progress:
            progress(done, total, label)

    synthetic = _MeasuredFields()
    for identifier, field, truth in _synthetic_fields(records):
        synthetic.add(field, identifier, truth)
        step("synthetic LR fields + VIS detections")
    real, samples = _MeasuredFields(), []
    for field, metadata in _archive_fields(archive_fields.load_collection()):
        real.add(field, metadata["parent_id"], None)
        samples.append(metadata)
        step("multipoint Euclid LR fields + VIS detections")
    if len(samples) != expected:
        raise RuntimeError(
            "multipoint archive yielded "
            f"{len(samples)} samples; manifest reports {expected}"
        )
    population, population_with_training = population_variants(synthetic.pixels.count)
    payload = {
        "version": VERSION,
        "provenance": {
            "generated_at": datetime.now(UTC).isoformat(),
            "input_fingerprint": inputs["fingerprint"],
            "inputs": inputs,
        },
        "geometry": {
            "tile_size": TILE_SIZE,
            "analysis_size": ANALYSIS_SIZE,
            "pixel_scale_arcsec": PIXEL_SCALE_ARCSEC,
            "field_area_arcmin2": FIELD_AREA_ARCMIN2,
        },
        "samples": {
            "synthetic": synthetic.summary() | {"splits": ["test", "validate"]},
            "real": real.summary() | {
                "parent_ids": sorted(real.pixels.parent_sample_counts),
                "parent_sample_counts": real.pixels.parent_sample_counts,
                "archive_collection_fingerprint": archive["collection_fingerprint"],
                "archive_manifest_fingerprint": archive.get("manifest_fingerprint"),
                "source_summary": archive_source_summary(archive),
                "samples": samples,
            },
        },
        "fields": field_comparison(synthetic.pixels, real.pixels) | {
            "source_detection": detection_payload(synthetic.detections, real.detections),
        },
        "population": population,
        "population_with_training": population_with_training,
    }
    if comparison_input_state()["fingerprint"] != inputs["fingerprint"]:
        raise RuntimeError("comparison inputs changed while statistics were being built; retry")
    _write_comparison(payload)
    return payload


class _MeasuredFields:
    """The pixel statistics and the VIS detections of one set of fields."""

    def __init__(self) -> None:
        self.pixels = FieldMeasurements()
        self.detections = DetectionAccumulator()

    def add(self, field: np.ndarray, parent_id: str, truth: list[dict[str, Any]] | None) -> None:
        """Measure one field; ``truth`` has its sources when they are known."""
        data = normalized_field(field)
        self.pixels.add(data, parent_id=parent_id)
        self.detections.add(data[..., 0], truth)

    def summary(self) -> dict[str, Any]:
        return {
            "fields": self.pixels.count,
            "area_arcmin2": self.pixels.count * FIELD_AREA_ARCMIN2,
            "independent_parents": self.pixels.independent_parent_count,
        }


def _synthetic_fields(records: list[Path]) -> Iterator[tuple[str, np.ndarray, list[dict[str, Any]]]]:
    """Identifier, pixels and sources of every field in the records."""
    for record in records:
        sources = read_sources(os.fspath(
            record.with_name(f"{record.stem.replace('dirty_', 'sources_')}.csv")))
        for index, raw in enumerate(tf.data.TFRecordDataset([os.fspath(record)])):
            pixels = np.asarray(deserialize_image(raw).data, dtype=np.float32)
            yield f"{record.stem}:{index}", pixels, sources.get(index, [])


def _archive_fields(collection: archive_fields.Collection) -> Iterator[tuple[np.ndarray, dict[str, Any]]]:
    """The pixels and the provenance of every field that may be compared."""
    for field in collection.comparison_fields:
        metadata = dataclasses.asdict(field)
        del metadata["path"]
        yield collection.load(field), metadata


def _comparable_field_count(archive: Mapping[str, Any]) -> int:
    """Number of Euclid fields that a build compares; an error when the collection is not usable."""
    unavailable = archive_unavailable_reason(dict(archive))
    if unavailable is not None:
        raise FileNotFoundError(f"multipoint Euclid archive collection unavailable: {unavailable}")
    if not archive.get("collection_fingerprint"):
        raise FileNotFoundError("multipoint Euclid archive collection has no collection fingerprint")
    count = int(archive.get("comparison_sample_count") or 0)
    if count <= 0:
        raise FileNotFoundError("multipoint Euclid archive collection has no completed samples")
    return count


def _measured_inputs(inputs: Mapping[str, Any]) -> tuple[Any, ...]:
    """The inputs whose pixels or truth went into the field statistics."""
    synthetic = inputs.get("synthetic", {})
    return (
        inputs.get("archive", {}).get("collection_fingerprint"),
        synthetic.get("records"),
        synthetic.get("current_sources"),
    )


def _comparison_cache_state(inputs: Mapping[str, Any]) -> dict[str, Any]:
    cached = read_json(comparison_path())
    fingerprint = None if cached is None else cached.get("provenance", {}).get("input_fingerprint")
    schema_current = cached is not None and cached.get("version") == VERSION
    if cached is None:
        reason = "comparison cache has not been built"
    elif not schema_current:
        reason = "comparison cache uses an older schema"
    elif not (inputs["archive"].get("ready") and inputs["archive"].get("collection_fingerprint")):
        reason = "multipoint Euclid archive collection is unavailable"
    elif fingerprint != inputs["fingerprint"]:
        reason = "comparison inputs changed"
    else:
        reason = None
    return {
        "present": cached is not None,
        "schema_current": schema_current,
        "fresh": reason is None,
        "reason": reason,
        "cached_input_fingerprint": fingerprint,
        "current_input_fingerprint": inputs["fingerprint"],
    }


def _write_comparison(payload: Mapping[str, Any]) -> None:
    write_text(comparison_path(), json.dumps(payload, indent=2, sort_keys=True))
