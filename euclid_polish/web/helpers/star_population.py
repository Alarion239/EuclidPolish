"""Q1 PHZ number counts plus Euclid-only stellar colours."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from euclid_polish.io.tolerant import finite
from euclid_polish.population.calibration.artifacts import star_candidate_path
from euclid_polish.population.calibration.star_density import stellar_density_comparison
from euclid_polish.population.calibration.star_sample import read_rows, star_color_rows
from euclid_polish.population.fields.geometry import FIELD_AREA_ARCMIN2
from euclid_polish.population.survey.star_colors import (
    q1_gaia_color_catalog_path,
    q1_gaia_color_meta_path,
    q1_stellar_color_catalog_path,
    q1_stellar_color_meta_path,
)
from euclid_polish.population.survey.star_counts import (
    q1_star_counts_path,
)
from euclid_polish.sky.generation.stellar_sed import (
    STAR_COLOR_MODEL_KIND,
)
from euclid_polish.sky.observation.calibration_release import population_dir
from euclid_polish.web.helpers.comparison_inputs import source_catalogs

_STAR_DISTRIBUTION_VERSION = 16


def star_distribution_path(*, include_training: bool = False) -> Path:
    return (
        population_dir()
        / (
            "star_distribution_with_training.json"
            if include_training else "star_distribution.json"
        )
    )


def _distribution_source_signature(
    *, include_training: bool = False,
) -> dict[str, int | None]:
    def modified(path: Path) -> int | None:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return None

    signature = {
        "euclid_mtime_ns": modified(q1_stellar_color_catalog_path()),
        "euclid_meta_mtime_ns": modified(q1_stellar_color_meta_path()),
        "gaia_mtime_ns": modified(q1_gaia_color_catalog_path()),
        "gaia_meta_mtime_ns": modified(q1_gaia_color_meta_path()),
        "q1_phz_star_counts_mtime_ns": modified(q1_star_counts_path()),
    }
    synthetic_sources = source_catalogs(include_training=include_training)
    signature.update({
        f"synthetic_{path.name}_mtime_ns": modified(path)
        for path in synthetic_sources
    })
    return signature


def _star_distribution_from_rows(
    euclid_rows: list[dict[str, str]],
    gaia_rows: list[dict[str, str]],
    *,
    calibration_fingerprint: str | None,
    color_model: dict[str, Any] | None = None,
    stellar_model: dict[str, Any] | None = None,
    area_arcmin2: float | None = None,
    gaia_area_arcmin2: float | None = None,
    gaia_sampling: dict[str, Any] | None = None,
    synthetic_rows: list[dict[str, str]] | None = None,
    synthetic_area_arcmin2: float = 0.0,
    synthetic_scope: str = "test + validation",
) -> dict[str, Any]:
    """Count the Euclid colour sample and compare stellar densities.

    The counts describe the Q1 point-source sample the stellar prior fits its
    colours on (Euclid alone; no Gaia match).
    """
    pointlike_over_09 = sum(
        int((probability := finite(row.get("point_like_prob"))) is not None
            and probability >= 0.9)
        for row in euclid_rows
    )
    color_rows = int(star_color_rows(euclid_rows)["weight"].size)
    has_fit = bool(
        color_model and color_model.get("kind") == STAR_COLOR_MODEL_KIND
    )
    density_comparison = None
    if (
        has_fit and stellar_model is not None
        and area_arcmin2 is not None and gaia_area_arcmin2 is not None
    ):
        density_comparison = stellar_density_comparison(
            euclid_rows,
            gaia_rows,
            stellar_model,
            euclid_area_arcmin2=area_arcmin2,
            gaia_area_arcmin2=gaia_area_arcmin2,
            synthetic_rows=synthetic_rows,
            synthetic_area_arcmin2=synthetic_area_arcmin2,
            synthetic_scope=synthetic_scope,
        )

    return {
        "version": _STAR_DISTRIBUTION_VERSION,
        "calibration_fingerprint": calibration_fingerprint,
        "source_signature": _distribution_source_signature(),
        "color_sample_rows": len(euclid_rows),
        "color_rows_used": color_rows,
        "pointlike_over_0_9": int(pointlike_over_09),
        "density_comparison": density_comparison,
        "gaia_sampling": gaia_sampling,
    }


def _write_star_distribution(
    payload: dict[str, Any], *, include_training: bool = False,
) -> None:
    output = star_distribution_path(include_training=include_training)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")))
    os.replace(temporary, output)


#: In-process memo of the last computed distribution per ``include_training``
#: variant, keyed by (calibration fingerprint, source signature): a GET must
#: never write into ``data/``, so a stale on-disk cache is recomputed in memory
#: once per input state; only POST jobs (``persist=True``) write the cache.
_DISTRIBUTION_MEMO: dict[bool, tuple[tuple[Any, Any], dict[str, Any]]] = {}


def star_distribution_payload(
    *, include_training: bool = False, persist: bool = False,
) -> dict[str, Any] | None:
    """Read stellar diagnostics for current or catalogue-only all splits.

    Read-only unless ``persist`` (the fit job): a missing or stale cache is
    computed in memory and memoised for this process.
    """
    try:
        candidate = json.loads(star_candidate_path().read_text())
    except (OSError, json.JSONDecodeError):
        candidate = None
    fingerprint = (
        str(candidate.get("fingerprint"))
        if isinstance(candidate, dict) and candidate.get("fingerprint") else None
    )
    try:
        cached = json.loads(star_distribution_path(
            include_training=include_training,
        ).read_text())
    except (OSError, json.JSONDecodeError):
        cached = None
    signature = _distribution_source_signature(
        include_training=include_training,
    )
    if (
        isinstance(cached, dict)
        and cached.get("version") == _STAR_DISTRIBUTION_VERSION
        and cached.get("calibration_fingerprint") == fingerprint
        and cached.get("source_signature") == signature
    ):
        return cached
    memo_key = (fingerprint, json.dumps(signature, sort_keys=True, default=str))
    memo = _DISTRIBUTION_MEMO.get(include_training)
    if memo is not None and memo[0] == memo_key:
        if persist:
            _write_star_distribution(memo[1], include_training=include_training)
        return memo[1]
    if not q1_stellar_color_catalog_path().is_file() or not q1_gaia_color_catalog_path().is_file():
        return None
    try:
        catalogue_meta = json.loads(q1_stellar_color_meta_path().read_text())
        area_arcmin2 = float(catalogue_meta.get("area_arcmin2") or 0.0)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        area_arcmin2 = 0.0
    try:
        gaia_meta = json.loads(q1_gaia_color_meta_path().read_text())
        gaia_area_arcmin2 = float(gaia_meta.get("area_arcmin2") or 0.0)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        gaia_meta = None
        gaia_area_arcmin2 = 0.0
    source_csvs = source_catalogs(include_training=include_training)
    synthetic_rows: list[dict[str, str]] = []
    synthetic_fields = 0
    for path in source_csvs:
        rows = read_rows(path)
        synthetic_rows.extend(rows)
        synthetic_fields += len({
            int(row["field_index"])
            for row in rows
            if str(row.get("field_index", "")).strip()
        })
    payload = _star_distribution_from_rows(
        read_rows(q1_stellar_color_catalog_path()),
        read_rows(q1_gaia_color_catalog_path()),
        calibration_fingerprint=fingerprint,
        color_model=(
            candidate.get("color_model")
            if isinstance(candidate, dict) else None
        ),
        stellar_model=candidate if isinstance(candidate, dict) else None,
        area_arcmin2=area_arcmin2,
        gaia_area_arcmin2=gaia_area_arcmin2,
        gaia_sampling=gaia_meta,
        synthetic_rows=synthetic_rows,
        synthetic_area_arcmin2=synthetic_fields * FIELD_AREA_ARCMIN2,
        synthetic_scope=(
            "training + test + validation" if include_training
            else "test + validation"
        ),
    )
    payload["source_signature"] = signature
    payload["synthetic_splits"] = [
        split for split in ("train", "test", "validate")
        if any(path.stem == f"sources_{split}" for path in source_csvs)
    ]
    payload["training_included"] = bool(
        include_training and "train" in payload["synthetic_splits"]
    )
    payload["training_catalog_only"] = payload["training_included"]
    _DISTRIBUTION_MEMO[include_training] = (memo_key, payload)
    if persist:
        _write_star_distribution(payload, include_training=include_training)
    return payload
