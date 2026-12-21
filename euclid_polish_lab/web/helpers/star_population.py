"""Star counts and colors of the console: the comparison of survey, fit and synthetic fields, cached."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from euclid_polish.io.tolerant import finite, read_json
from euclid_polish.sky.generation.stellar_sed import STAR_COLOR_MODEL_KIND
from euclid_polish_lab.io import fs_stamp
from euclid_polish_lab.io.atomic import write_text
from euclid_polish_lab.population.calibration.artifacts import star_candidate_path
from euclid_polish_lab.population.calibration.star_density import stellar_density_comparison
from euclid_polish_lab.population.calibration.star_sample import (
    POINT_LIKE_MIN,
    StarRows,
    read_rows,
    star_color_rows,
)
from euclid_polish_lab.population.fields.geometry import FIELD_AREA_ARCMIN2
from euclid_polish_lab.population.survey.star_colors import (
    q1_gaia_color_catalog_path,
    q1_gaia_color_meta_path,
    q1_stellar_color_catalog_path,
    q1_stellar_color_meta_path,
)
from euclid_polish_lab.population.survey.star_counts import q1_star_counts_path
from euclid_polish_lab.sky.observation.calibration_release import population_dir
from euclid_polish_lab.web.helpers.comparison_inputs import source_catalogs

_STAR_DISTRIBUTION_VERSION = 16

#: The last computed distribution with and without the training fields, and the state of its inputs. A GET
#: must not write into ``data/``, so it computes a stale cache again in memory, once per state of the inputs;
#: only the fit job (``persist=True``) writes the file.
_DISTRIBUTION_MEMO: dict[bool, tuple[dict[str, Any], dict[str, Any]]] = {}


def star_distribution_path(*, include_training: bool = False) -> Path:
    """The cached comparison, of the test and validation fields or of all fields."""
    name = "star_distribution_with_training.json" if include_training else "star_distribution.json"
    return population_dir() / name


def star_distribution_payload(
    *, include_training: bool = False, persist: bool = False,
) -> dict[str, Any] | None:
    """The comparison of star densities for the stars page.

    Parameters
    ----------
    include_training : bool
        Whether the source list of the training fields counts too.
    persist : bool
        Whether to write a newly computed comparison to the cache file.

    Returns
    -------
    dict or None
        ``None`` while the Q1 color sample or its Gaia stars are not queried yet.
    """
    candidate = read_json(star_candidate_path()) or {}
    state = {
        "version": _STAR_DISTRIBUTION_VERSION,
        "calibration_fingerprint": (
            str(candidate["fingerprint"]) if candidate.get("fingerprint") else None),
        "source_signature": _source_signature(include_training),
    }
    cached = read_json(star_distribution_path(include_training=include_training))
    if cached and all(cached.get(key) == value for key, value in state.items()):
        return cached
    known_state, payload = _DISTRIBUTION_MEMO.get(include_training, (None, None))
    if payload is None or known_state != state:
        if not (q1_stellar_color_catalog_path().is_file() and q1_gaia_color_catalog_path().is_file()):
            return None
        payload = state | _computed_distribution(candidate, include_training)
        _DISTRIBUTION_MEMO[include_training] = (state, payload)
    if persist:
        write_text(
            star_distribution_path(include_training=include_training),
            json.dumps(payload, separators=(",", ":")))
    return payload


def _source_signature(include_training: bool) -> dict[str, int | None]:
    """Modification time of every file that the comparison reads."""
    files = {
        "euclid": q1_stellar_color_catalog_path(),
        "euclid_meta": q1_stellar_color_meta_path(),
        "gaia": q1_gaia_color_catalog_path(),
        "gaia_meta": q1_gaia_color_meta_path(),
        "q1_phz_star_counts": q1_star_counts_path(),
    } | {f"synthetic_{path.name}": path for path in source_catalogs(include_training=include_training)}
    return {f"{name}_mtime_ns": fs_stamp.stat_key(path)[1] for name, path in files.items()}


def _computed_distribution(candidate: dict[str, Any], include_training: bool) -> dict[str, Any]:
    catalogs = source_catalogs(include_training=include_training)
    splits = [
        split for split in ("train", "test", "validate")
        if any(path.stem == f"sources_{split}" for path in catalogs)
    ]
    gaia_meta = read_json(q1_gaia_color_meta_path())
    training_included = include_training and "train" in splits
    return _star_distribution_from_rows(
        _survey_rows(q1_stellar_color_catalog_path(), read_json(q1_stellar_color_meta_path())),
        _survey_rows(q1_gaia_color_catalog_path(), gaia_meta),
        _synthetic_rows(catalogs),
        candidate,
        synthetic_scope="training + test + validation" if include_training else "test + validation",
    ) | {
        "gaia_sampling": gaia_meta,
        "synthetic_splits": splits,
        "training_included": training_included,
        "training_catalog_only": training_included,
    }


def _survey_rows(catalog: Path, meta: dict[str, Any] | None) -> StarRows:
    return StarRows(read_rows(catalog), finite((meta or {}).get("area_arcmin2")) or 0.0)


def _synthetic_rows(catalogs: Sequence[Path]) -> StarRows:
    """The sources of some source lists and the area of their fields."""
    rows: list[dict[str, str]] = []
    fields = 0
    for path in catalogs:
        found = read_rows(path)
        rows.extend(found)
        fields += len({int(row["field_index"]) for row in found if str(row.get("field_index", "")).strip()})
    return StarRows(rows, fields * FIELD_AREA_ARCMIN2)


def _star_distribution_from_rows(
    euclid: StarRows, gaia: StarRows, synthetic: StarRows, candidate: dict[str, Any], *, synthetic_scope: str,
) -> dict[str, Any]:
    """Count the Q1 color sample and compare the star densities with the fitted ``candidate``."""
    probabilities = [finite(row.get("point_like_prob")) for row in euclid.rows]
    has_fit = (candidate.get("color_model") or {}).get("kind") == STAR_COLOR_MODEL_KIND
    return {
        "color_sample_rows": len(euclid.rows),
        "color_rows_used": star_color_rows(euclid.rows).count,
        "pointlike_over_0_9": sum(value is not None and value >= POINT_LIKE_MIN for value in probabilities),
        "density_comparison": stellar_density_comparison(
            euclid, gaia, synthetic, candidate, synthetic_scope=synthetic_scope) if has_fit else None,
    }
