"""Saved combiners: ``combiner.json`` with ``combiner.npz``."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from euclid_polish.eval.combiner.asinh_space import BAND_NAMES
from euclid_polish.eval.combiner.rbf_gate import GATE_LEVEL_RANGE, RawIncrementalMinMeanMaxRBFCombiner
from euclid_polish.eval.combiner.registry import (
    _RAW_FEATURE_NAMES,
    COMBINER_MODELS,
    combiner_model_spec,
    normalize_model_kind,
)
from euclid_polish.eval.spatial_gate import (
    SPATIAL_GATE_KIND,
    SpatialGateCombiner,
    load_spatial_gate,
    save_spatial_gate,
)

#: Every fitted combiner type ``load_combiner`` can return.
Combiner = RawIncrementalMinMeanMaxRBFCombiner | SpatialGateCombiner


def _combiner_dir(base_dir: str, artifact_dir: str | None = None) -> str:
    return os.path.join(base_dir, artifact_dir or combiner_model_spec().artifact_dir)


def combiner_artifact_fingerprint(base_dir: str, artifact_dir: str) -> str | None:
    digest = hashlib.sha256()
    for filename in ("combiner.json", "combiner.npz"):
        path = os.path.join(_combiner_dir(base_dir, artifact_dir), filename)
        try:
            with open(path, "rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
        except OSError:
            return None
        digest.update(filename.encode())
    return digest.hexdigest()


def save_combiner(comb: Combiner, base_dir: str, *,
                  artifact_dir: str | None = None) -> None:
    if isinstance(comb, SpatialGateCombiner):
        expected = combiner_model_spec(SPATIAL_GATE_KIND).artifact_dir
        if artifact_dir is not None and artifact_dir != expected:
            raise ValueError(
                f"artifact directory {artifact_dir!r} does not match the spatial gate")
        save_spatial_gate(comb, _combiner_dir(base_dir, expected))
        return
    if not isinstance(comb, RawIncrementalMinMeanMaxRBFCombiner):
        raise TypeError(f"unsupported combiner type {type(comb).__name__}")
    kind = normalize_model_kind(comb.kind)
    expected_artifact_dir = combiner_model_spec(kind).artifact_dir
    if artifact_dir is not None and artifact_dir != expected_artifact_dir:
        raise ValueError(
            f"artifact directory {artifact_dir!r} does not match {kind!r}")
    directory = _combiner_dir(base_dir, artifact_dir or expected_artifact_dir)
    os.makedirs(directory, exist_ok=True)
    np.savez_compressed(
        os.path.join(directory, "combiner.npz"),
        coefficients=np.asarray(comb.coefficients, np.float32),
        global_logits=np.asarray(
            np.zeros(len(comb.member_labels), np.float32)
            if comb.global_logits is None else comb.global_logits,
            np.float32),
        centers=np.asarray(comb.centers, np.float32),
        scales=np.asarray(comb.scales, np.float32),
        sigmas=np.asarray(comb.sigmas, np.float32),
        increment_ids=np.asarray(comb.increment_ids, np.int32),
        reference_features=np.asarray(comb.reference_features, np.float32),
        output_floors=np.asarray(comb.output_floors, np.float32),
    )
    manifest = {
        "schema": 9,
        "kind": kind,
        "feature_names": list(_RAW_FEATURE_NAMES),
        "member_labels": list(comb.member_labels),
        "n_kernels": int(comb.n_kernels),
        "band_names": list(comb.band_names),
        "level_range": list(comb.level_range),
        "records_fp": comb.records_fp,
        "starfull": bool(comb.starfull),
        "val_l1": comb.val_l1,
        "baseline_member_index": comb.baseline_member_index,
        "fit_meta": comb.fit_meta,
    }
    with open(os.path.join(directory, "combiner.json"), "w") as handle:
        json.dump(manifest, handle, indent=2)


def load_combiner(base_dir: str, *, member_labels: list[str] | None = None,
                  artifact_dir: str | None = None,
                  available_labels: list[str] | None = None) -> Combiner | None:
    """Load one active combiner artifact; retired formats are rejected.

    ``member_labels`` demands the exact fitted list; ``available_labels``
    only that every member the combiner reads is among them (a spatial gate
    reads its active members, an RBF all of its members)."""
    directory = _combiner_dir(base_dir, artifact_dir)
    if artifact_dir == combiner_model_spec(SPATIAL_GATE_KIND).artifact_dir:
        return load_spatial_gate(directory, member_labels=member_labels,
                                 available_labels=available_labels)
    manifest_path = os.path.join(directory, "combiner.json")
    arrays_path = os.path.join(directory, "combiner.npz")
    if not (os.path.isfile(manifest_path) and os.path.isfile(arrays_path)):
        return None
    try:
        with open(manifest_path) as handle:
            manifest = json.load(handle)
        manifest_kind = normalize_model_kind(manifest.get("kind"))
        expected_kind = next((
            kind for kind, spec in COMBINER_MODELS.items()
            if spec.artifact_dir == (artifact_dir or combiner_model_spec().artifact_dir)
        ), None)
        if expected_kind is not None and manifest_kind != expected_kind:
            return None
        if manifest.get("feature_names") != list(_RAW_FEATURE_NAMES):
            return None
        labels = [str(value) for value in manifest["member_labels"]]
        if member_labels is not None and labels != [str(value) for value in member_labels]:
            return None
        if available_labels is not None and not set(labels) <= set(map(str, available_labels)):
            return None
        arrays = np.load(arrays_path)
        return RawIncrementalMinMeanMaxRBFCombiner(
            member_labels=labels,
            n_kernels=int(manifest.get("n_kernels", 0)),
            coefficients=arrays["coefficients"],
            global_logits=arrays["global_logits"],
            centers=arrays["centers"],
            scales=arrays["scales"],
            sigmas=arrays["sigmas"],
            increment_ids=arrays["increment_ids"],
            reference_features=arrays["reference_features"],
            output_floors=arrays["output_floors"],
            baseline_member_index=manifest.get("baseline_member_index"),
            band_names=tuple(manifest.get("band_names", BAND_NAMES)),
            level_range=tuple(manifest.get("level_range", GATE_LEVEL_RANGE)),
            records_fp=manifest.get("records_fp"),
            starfull=bool(manifest.get("starfull", True)),
            val_l1=manifest.get("val_l1"),
            kind=manifest_kind,
            fit_meta=manifest.get("fit_meta", {}),
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None
