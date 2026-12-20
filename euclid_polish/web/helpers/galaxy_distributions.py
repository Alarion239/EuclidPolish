"""Compact, plot-ready galaxy population marginals for the WebUI."""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.io.tolerant import read_json
from euclid_polish.population.calibration.artifacts import joint_galaxy_candidate_path
from euclid_polish.population.calibration.galaxy_candidate import joint_galaxy_candidate
from euclid_polish.population.census.files import (
    euclid_catalog_meta_path,
    euclid_catalog_path,
    euclid_phz_pdf_path,
)
from euclid_polish.population.distributions.census import COLOR_VIS_SNR_FLOOR, read_census
from euclid_polish.population.distributions.corner import build_galaxy_corner
from euclid_polish.population.distributions.cosmos import read_cosmos
from euclid_polish.population.distributions.curves import COLOR_PANELS, LOG_RADIUS_EDGES, RADIUS_MAX_ARCSEC
from euclid_polish.population.distributions.fitted import read_fitted
from euclid_polish.population.distributions.generated import read_generated
from euclid_polish.population.distributions.magnitude_radius import magnitude_radius_maps
from euclid_polish.population.distributions.survey import read_survey_counts, read_survey_sizes
from euclid_polish.population.survey.galaxy_counts import (
    q1_galaxy_counts_path,
    q1_galaxy_fit_path,
)
from euclid_polish.population.survey.galaxy_sizes import (
    q1_galaxy_radius_statistics_path,
)
from euclid_polish.sky.observation.calibration_release import (
    population_dir,
)
from euclid_polish.web.helpers.comparison_inputs import source_catalogs
from euclid_polish.web.helpers.galaxy_corner import orient_joint_pair, split_joint_pairs

ARTIFACT_VERSION = 26
def artifact_path() -> Path:
    return population_dir() / "galaxy_distributions.json"


def joint_pairs_path() -> Path:
    """Sidecar holding the pair-explorer grids, kept out of the page payload."""
    return artifact_path().with_name("galaxy_joint_pairs.json")


def _signature(path: Path) -> dict[str, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return {"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def _inputs() -> dict[str, Any]:
    synthetic_sources = source_catalogs()
    synthetic_sources_with_training = source_catalogs(include_training=True)
    training_sources = [
        path for path in synthetic_sources_with_training
        if path.stem == "sources_train"
    ]
    synthetic_clean = [
        path.with_name(path.name.replace("sources_", "clean_").replace(".csv", ".tfrecord"))
        for path in synthetic_sources
    ]
    return {
        "euclid_csv": _signature(euclid_catalog_path()),
        "euclid_meta": _signature(euclid_catalog_meta_path()),
        "euclid_phz_pdf": _signature(euclid_phz_pdf_path()),
        "q1_galaxy_counts": _signature(q1_galaxy_counts_path()),
        "q1_galaxy_fit": _signature(q1_galaxy_fit_path()),
        "q1_galaxy_radius": _signature(q1_galaxy_radius_statistics_path()),
        "joint_galaxy_candidate": _signature(joint_galaxy_candidate_path()),
        "cosmos": _signature(Path(Config.COSMOS_POPULATION_PRIOR_PATH)),
        "fit": _signature(Path(Config.JOINT_GALAXY_POPULATION_FIT_PATH)),
        "synthetic_sources": {
            path.name: _signature(path) for path in synthetic_sources
        },
        "synthetic_training_sources": {
            path.name: _signature(path) for path in training_sources
        },
        "synthetic_clean": {
            path.name: _signature(path) for path in synthetic_clean
        },
    }


def _empty_parameters() -> dict[str, dict[str, Any]]:
    color_panels = {
        key: {
            "label": label,
            "x_label": f"{label} (AB mag, 2FWHM apertures)",
            "density_unit": "objects / arcmin² / mag",
            "note": (
                "Euclid colours are raw forced-photometry flux ratios with "
                f"VIS 2FWHM S/N ≥ {COLOR_VIS_SNR_FLOOR:g} and positive "
                "ratios (measurement noise included). Generated colours are "
                "the deconvolved draws stored in the source catalogues; "
                "their scatter should sit below the raw Euclid scatter at "
                "fixed depth."
            ),
            "series": {},
        }
        for key, label, _numerator, _denominator, _synthetic in COLOR_PANELS
    }
    return {
        **color_panels,
        "magnitude": {
            "label": "Apparent brightness",
            "x_label": "catalogue AB magnitude (native estimator)",
            "density_unit": "objects / arcmin² / mag",
            "note": (
                "Direct catalogue measurements only. Curves retain their native "
                "VIS or HST/F814W passband, PSF treatment, and flux estimator; "
                "no F814W-to-VIS transfer is drawn. Generated curves come from "
                "the current source records, not the analytic law."
            ),
            "series": {},
            "photometry_series": {},
            "photometry_missing": [],
        },
        "radius": {
            "label": "Angular size",
            "x_label": "log₁₀ radius (arcsec)",
            "x_domain": [
                float(LOG_RADIUS_EDGES[0]),
                float(np.log10(RADIUS_MAX_ARCSEC)),
            ],
            "density_unit": "objects / arcmin² / dex",
            "note": (
                "The fitted quantity is the science-clean PHZ/MER "
                "circularized VIS Sérsic effective radius, "
                "Rₑ,circ = Rₑ,major√q. Detection, Kron, and COSMOS curves are diagnostics "
                "only and do not enter the generator fit. "
                "Generated Rₑ is nominal continuous-space geometry over "
                "0.03–10 arcsec (up to 100 native VIS pixels), including "
                "values below one 0.05 arcsec HR pixel. The separately labelled "
                "clean-image half-light curve is measured after rendering and "
                "has a one-pixel resolution floor. Normalized shape "
                "controls are unit-integral probability densities per dex "
                "and remain separate from catalogue sky-density controls."
            ),
            "series": {},
            "radius_series": {},
            "radius_missing": [],
        },
    }


def _training_variant(
    parameters: dict[str, Any],
    current_synthetic: dict[str, Any],
) -> dict[str, Any] | None:
    """Build the catalogue-only all-split overlay without training images."""
    source_paths = source_catalogs(include_training=True)
    if not any(path.stem == "sources_train" for path in source_paths):
        return None
    training_parameters = copy.deepcopy(parameters)
    synthetic = read_generated(
        training_parameters,
        source_paths,
        include_training=True,
        measure_clean_images=False,
    )
    if not synthetic.get("training_included"):
        return None
    # Direct clean-image radii are deliberately kept from test+validation.
    # They remain a valid curve with their own area; the all-split catalogue
    # pass must not erase or renormalize them over the training footprint.
    for key in (
        "measured_radius_rows", "measured_radius_fraction",
    ):
        synthetic[key] = current_synthetic.get(key, 0)
    coverage = synthetic.setdefault("parameter_coverage", {})
    current_coverage = current_synthetic.get("parameter_coverage", {})
    if "clean_half_light" in current_coverage:
        coverage["clean_half_light"] = current_coverage["clean_half_light"]
    joint_maps = magnitude_radius_maps(synthetic)
    return {
        "sources": {"synthetic": synthetic},
        "parameters": training_parameters,
        "joint_maps": joint_maps,
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")))
    os.replace(temporary, path)


def build_galaxy_distributions(progress: Callable[[int, int, str], None] | None = None) -> dict[str, Any]:
    tick = progress or (lambda _done, _total, _label: None)
    parameters = _empty_parameters()
    tick(0, 6, "read Euclid MER + PHZ")
    euclid = read_census(parameters, tick)
    tick(2, 6, "read progressive Q1 MER + PHZ bright-galaxy counts")
    q1_counts = read_survey_counts(parameters)
    q1_radius = read_survey_sizes(parameters)
    tick(3, 6, "read COSMOS2025")
    cosmos = read_cosmos(parameters)
    tick(4, 6, "measure current generated fields")
    synthetic = read_generated(parameters, source_catalogs(), tick)
    tick(5, 6, "reconstruct fitted distribution")
    fit = read_fitted(parameters)
    try:
        corner = build_galaxy_corner(
            euclid_catalog_path(), joint_galaxy_candidate(),
        )
    except ValueError as exc:
        corner = {"available": False, "detail": str(exc)}
    corner, joint_pairs = split_joint_pairs(corner)
    joint_maps = magnitude_radius_maps(synthetic)
    training_variant = _training_variant(parameters, synthetic)
    payload = {
        "version": ARTIFACT_VERSION,
        "inputs": _inputs(),
        "sources": {
            "euclid": euclid, "synthetic": synthetic,
            "cosmos": cosmos, "fit": fit,
            "q1_radius": q1_radius,
        },
        "q1_counts": q1_counts,
        "q1_radius": q1_radius,
        "joint_maps": joint_maps,
        "corner": corner,
        "parameters": parameters,
        "training_variant": training_variant,
    }
    # The sidecar lands first so a completed main artifact never points at
    # explorer grids from an older build.
    _write_json_atomic(joint_pairs_path(), joint_pairs)
    _write_json_atomic(artifact_path(), payload)
    tick(6, 6, "galaxy-distribution plots ready")
    return payload


def read_galaxy_distributions(
    *, include_training: bool = False,
) -> dict[str, Any]:
    payload = read_json(artifact_path())
    stale = not payload or payload.get("version") != ARTIFACT_VERSION or payload.get("inputs") != _inputs()
    if not payload:
        payload = {
            "version": ARTIFACT_VERSION,
            "sources": {},
            "q1_counts": {"available": False},
            "q1_radius": {"available": False},
            "joint_maps": {"available": False},
            "corner": {"available": False},
            "parameters": _empty_parameters(),
        }
    training_variant = payload.pop("training_variant", None)
    training_available = isinstance(training_variant, dict)
    if include_training and training_available:
        variant_sources = training_variant.get("sources")
        if isinstance(variant_sources, dict):
            payload.setdefault("sources", {}).update(variant_sources)
        if isinstance(training_variant.get("parameters"), dict):
            payload["parameters"] = training_variant["parameters"]
        if isinstance(training_variant.get("joint_maps"), dict):
            payload["joint_maps"] = training_variant["joint_maps"]
    payload["training_included"] = bool(include_training and training_available)
    payload["training_variant_available"] = training_available

    # The archive job checkpoints after every aperture/bin request. Overlay
    # that small cache at read time so the plot can advance while the longer
    # query is still running, without rebuilding the other population layers.
    parameters = payload.get("parameters")
    if isinstance(parameters, dict):
        magnitude = parameters.get("magnitude")
        series = magnitude.get("photometry_series") if isinstance(magnitude, dict) else None
        if isinstance(series, dict):
            for key in [item for item in series if item.startswith("q1_vis_")]:
                del series[key]
        payload["q1_counts"] = read_survey_counts(parameters)
        payload["q1_radius"] = read_survey_sizes(parameters)
        sources = payload.setdefault("sources", {})
        if isinstance(sources, dict):
            sources["fit"] = read_fitted(parameters)
    return {**payload, "stale": stale, "artifact_path": str(artifact_path())}


def artifact_state() -> dict[str, Any]:
    """Freshness of the cached plot artifact, without shaping the payload
    (the realism overview's "galaxy plots" item on Synthetic › Status). Read-only."""
    path = artifact_path()
    payload = read_json(path)
    if not payload:
        return {"present": False, "stale": True, "reason": "galaxy plots have not been built",
                "version": None, "built_at": None}
    version_current = payload.get("version") == ARTIFACT_VERSION
    inputs_current = payload.get("inputs") == _inputs()
    if not version_current:
        reason: str | None = "the plot schema changed since the last build"
    elif not inputs_current:
        reason = "the Q1, generated or model inputs changed since the last build"
    else:
        reason = None
    try:
        built_at: str | None = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
    except OSError:
        built_at = None
    return {"present": True, "stale": reason is not None, "reason": reason,
            "version": payload.get("version"), "built_at": built_at}


def read_joint_pair(x_key: str, y_key: str) -> dict[str, Any]:
    """One pair-explorer view from the sidecar (``ValueError`` on bad keys)."""
    sidecar = read_json(joint_pairs_path())
    if not sidecar:
        return {
            "available": False,
            "detail": "Rebuild cached plots to draw the joint distributions.",
        }
    return orient_joint_pair(sidecar, x_key, y_key)
