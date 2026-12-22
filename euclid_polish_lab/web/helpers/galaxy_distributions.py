"""The galaxy page of the console: curves of every source, built by a job and served from a file."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from euclid_polish.config import Config
from euclid_polish.io.tolerant import read_json
from euclid_polish_lab.io.atomic import write_text
from euclid_polish_lab.population.calibration.artifacts import joint_galaxy_candidate_path
from euclid_polish_lab.population.calibration.galaxy_candidate import joint_galaxy_candidate
from euclid_polish_lab.population.census.files import (
    euclid_catalog_meta_path,
    euclid_catalog_path,
    euclid_phz_pdf_path,
)
from euclid_polish_lab.population.distributions.census import COLOR_VIS_SNR_FLOOR, read_census
from euclid_polish_lab.population.distributions.corner import build_galaxy_corner
from euclid_polish_lab.population.distributions.cosmos import read_cosmos
from euclid_polish_lab.population.distributions.curves import (
    COLOR_PANELS,
    LOG_RADIUS_EDGES,
    RADIUS_MAX_ARCSEC,
    SourceCurves,
)
from euclid_polish_lab.population.distributions.fitted import read_fitted
from euclid_polish_lab.population.distributions.generated import read_generated
from euclid_polish_lab.population.distributions.magnitude_radius import magnitude_radius_maps
from euclid_polish_lab.population.distributions.survey import read_survey_counts, read_survey_sizes
from euclid_polish_lab.population.survey.galaxy_counts import q1_galaxy_counts_path, q1_galaxy_fit_path
from euclid_polish_lab.population.survey.galaxy_sizes import q1_galaxy_radius_statistics_path
from euclid_polish_lab.sky.observation.calibration_release import population_dir
from euclid_polish_lab.web.helpers.american import american
from euclid_polish_lab.web.helpers.comparison_inputs import source_catalogs
from euclid_polish_lab.web.helpers.galaxy_corner import orient_joint_pair, split_joint_pairs

ARTIFACT_VERSION = 26
_STEPS = 6

#: The panels of the page by key, each with its labels and the curves drawn in it.
Parameters = dict[str, dict[str, Any]]


def artifact_path() -> Path:
    return population_dir() / "galaxy_distributions.json"


def joint_pairs_path() -> Path:
    """Sidecar holding the pair-explorer grids, kept out of the page payload."""
    return artifact_path().with_name("galaxy_joint_pairs.json")


def build_galaxy_distributions(progress: Callable[[int, int, str], None] | None = None) -> dict[str, Any]:
    """Read every source again, write the page and its sidecar, and return the page."""
    tick = progress or (lambda _done, _total, _label: None)
    parameters = _empty_parameters()
    tick(0, _STEPS, "read Euclid MER + PHZ")
    census = read_census(tick)
    _add_curves(parameters, "euclid", census)
    tick(3, _STEPS, "read COSMOS2025")
    cosmos = read_cosmos()
    _add_curves(parameters, "cosmos", cosmos)
    tick(4, _STEPS, "measure current generated fields")
    synthetic = read_generated(
        source_catalogs(),
        lambda done, total: tick(4, _STEPS, f"measure clean generated galaxies · {done}/{total}"))
    _add_curves(parameters, "synthetic", synthetic.curves)
    tick(5, _STEPS, "reconstruct fitted distribution")
    survey_and_fit = _refresh_survey_and_fit(parameters)
    corner, joint_pairs = split_joint_pairs(_corner())
    payload = {
        "version": ARTIFACT_VERSION,
        "inputs": _inputs(),
        "sources": {
            "euclid": census.summary,
            "synthetic": synthetic.curves.summary,
            "cosmos": cosmos.summary,
            "fit": survey_and_fit["fit"],
            "q1_radius": survey_and_fit["q1_radius"],
        },
        "q1_counts": survey_and_fit["q1_counts"],
        "q1_radius": survey_and_fit["q1_radius"],
        "joint_maps": magnitude_radius_maps(synthetic.sample),
        "corner": corner,
        "parameters": parameters,
        "training_variant": _training_variant(parameters, synthetic.curves.summary),
    }
    # The sidecar lands first so a completed main artifact never points at
    # explorer grids from an older build.
    for path, content in ((joint_pairs_path(), joint_pairs), (artifact_path(), payload)):
        write_text(path, json.dumps(content, separators=(",", ":")))
    tick(_STEPS, _STEPS, "galaxy-distribution plots ready")
    return payload


def _empty_parameters() -> Parameters:
    """The panels of the page without any curve."""
    color_panels = {
        panel.key: {
            "label": panel.label,
            "x_label": f"{panel.label} (AB mag, 2FWHM apertures)",
            "density_unit": "objects / arcmin² / mag",
            "note": (
                "Euclid colors are raw forced-photometry flux ratios with "
                f"VIS 2FWHM S/N ≥ {COLOR_VIS_SNR_FLOOR:g} and positive "
                "ratios (measurement noise included). Generated colors are "
                "the deconvolved draws stored in the source catalogs; "
                "their scatter should sit below the raw Euclid scatter at "
                "fixed depth."
            ),
            "series": {},
        }
        for panel in COLOR_PANELS
    }
    return {
        **color_panels,
        "magnitude": {
            "label": "Apparent brightness",
            "x_label": "catalog AB magnitude (native estimator)",
            "density_unit": "objects / arcmin² / mag",
            "note": (
                "Direct catalog measurements only. Curves retain their native "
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
            "x_domain": [float(LOG_RADIUS_EDGES[0]), math.log10(RADIUS_MAX_ARCSEC)],
            "density_unit": "objects / arcmin² / dex",
            "note": (
                "The fitted quantity is the science-clean PHZ/MER "
                "circularized VIS Sérsic effective radius, "
                "Rₑ,circ = Rₑ,major√q. Detection, Kron, and COSMOS curves are diagnostics "
                "only and do not enter the generator fit. "
                "Generated Rₑ is nominal continuous-space geometry over "
                "0.03–10 arcsec (up to 100 native VIS pixels), including "
                "values below one 0.05 arcsec HR pixel. The separately labeled "
                "clean-image half-light curve is measured after rendering and "
                "has a one-pixel resolution floor. Normalized shape "
                "controls are unit-integral probability densities per dex "
                "and remain separate from catalog sky-density controls."
            ),
            "series": {},
            "radius_series": {},
            "radius_missing": [],
        },
    }


def _add_curves(parameters: Parameters, source: str, curves: SourceCurves) -> None:
    """Draw the curves of one source, over those it drew before."""
    for key, density in curves.densities.items():
        parameters[key]["series"][source] = density
    parameters["magnitude"]["photometry_series"].update(curves.brightness)
    parameters["magnitude"]["photometry_missing"].extend(curves.missing_brightness)
    parameters["radius"]["radius_series"].update(curves.radii)
    parameters["radius"]["radius_missing"].extend(curves.missing_radii)


def _refresh_survey_and_fit(parameters: Parameters) -> dict[str, dict[str, Any]]:
    """Draw the counts and sizes of the survey and the fit as their files are now.

    Returns
    -------
    dict
        What is known about the three sources: ``q1_counts``, ``q1_radius`` and ``fit``.
    """
    magnitude, radius = parameters["magnitude"], parameters["radius"]
    brightness = _without(magnitude["photometry_series"], ("q1_vis_", "q1_fit_vis_", "generator_"))
    magnitude["photometry_series"] = brightness
    radius["radius_series"] = _without(radius["radius_series"], ("euclid_sersic_re", "fit_re"))
    # Only the sizes of the survey are ever reported as missing.
    radius["radius_missing"] = []
    counts = read_survey_counts(brightness.get("mer_vis_2fwhm", {}).get("trust_boundary"))
    sizes = read_survey_sizes()
    fit = read_fitted(counts.brightness.get("q1_vis_f2", {}))
    for source, curves in (("q1", counts), ("q1", sizes), ("fit", fit)):
        _add_curves(parameters, source, curves)
    return {"q1_counts": counts.summary, "q1_radius": sizes.summary, "fit": fit.summary}


def _without(curves: dict[str, Any], prefixes: tuple[str, ...]) -> dict[str, Any]:
    return {key: curve for key, curve in curves.items() if not key.startswith(prefixes)}


def _corner() -> dict[str, Any]:
    try:
        return build_galaxy_corner(euclid_catalog_path(), joint_galaxy_candidate())
    except ValueError as exc:
        return {"available": False, "detail": str(exc)}


def _training_variant(parameters: Parameters, synthetic: dict[str, Any]) -> dict[str, Any] | None:
    """The page with the training fields counted too, ``None`` when they have no source catalog.

    The half-light radii stay those of the test and validation images, ``synthetic`` being their summary:
    no training image is read.
    """
    catalogs = source_catalogs(include_training=True)
    if not any(path.stem == "sources_train" for path in catalogs):
        return None
    generated = read_generated(catalogs, measure_clean_images=False)
    summary = generated.curves.summary
    if not summary.get("training_included"):
        return None
    with_training = copy.deepcopy(parameters)
    _add_curves(with_training, "synthetic", generated.curves)
    for key in ("measured_radius_rows", "measured_radius_fraction"):
        summary[key] = synthetic.get(key, 0)
    clean_images = synthetic.get("parameter_coverage", {}).get("clean_half_light")
    if clean_images is not None:
        summary["parameter_coverage"]["clean_half_light"] = clean_images
    return {
        "sources": {"synthetic": summary},
        "parameters": with_training,
        "joint_maps": magnitude_radius_maps(generated.sample),
    }


def read_galaxy_distributions(*, include_training: bool = False) -> dict[str, Any]:
    """The page as it was built last, with the survey and the fit as they are now.

    The archive job writes its counts after every query. Reading them here lets the plot advance while the
    longer query runs, without building the other sources again.

    Parameters
    ----------
    include_training : bool
        Whether to count the training fields too, when the page was built with their source catalog.
    """
    payload = read_json(artifact_path())
    stale = not payload or payload.get("version") != ARTIFACT_VERSION or payload.get("inputs") != _inputs()
    if not payload:
        payload = {
            "version": ARTIFACT_VERSION,
            "sources": {},
            "joint_maps": {"available": False},
            "corner": {"available": False},
            "parameters": _empty_parameters(),
        }
    variant = payload.pop("training_variant", None)
    if include_training and variant:
        payload["sources"].update(variant["sources"])
        payload["parameters"] = variant["parameters"]
        payload["joint_maps"] = variant["joint_maps"]
    survey_and_fit = _refresh_survey_and_fit(payload["parameters"])
    payload["sources"]["fit"] = survey_and_fit["fit"]
    return american({
        **payload,
        "q1_counts": survey_and_fit["q1_counts"],
        "q1_radius": survey_and_fit["q1_radius"],
        "training_included": bool(include_training and variant),
        "training_variant_available": bool(variant),
        "stale": stale,
        "artifact_path": str(artifact_path()),
    })


def artifact_state() -> dict[str, Any]:
    """Whether the stored page is current, for the status page; reads only."""
    path = artifact_path()
    payload = read_json(path)
    if not payload:
        return {"present": False, "stale": True, "reason": "galaxy plots have not been built",
                "version": None, "built_at": None}
    reason = None
    if payload.get("version") != ARTIFACT_VERSION:
        reason = "the plot schema changed since the last build"
    elif payload.get("inputs") != _inputs():
        reason = "the Q1, generated or model inputs changed since the last build"
    try:
        built_at = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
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


def _inputs() -> dict[str, Any]:
    """Size and time of every file the page is built from; a stored page is stale when they differ."""
    catalogs = source_catalogs()
    training_catalogs = [
        path for path in source_catalogs(include_training=True) if path.stem == "sources_train"]
    clean_records = [
        path.with_name(path.name.replace("sources_", "clean_").replace(".csv", ".tfrecord"))
        for path in catalogs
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
        "synthetic_sources": {path.name: _signature(path) for path in catalogs},
        "synthetic_training_sources": {path.name: _signature(path) for path in training_catalogs},
        "synthetic_clean": {path.name: _signature(path) for path in clean_records},
    }


def _signature(path: Path) -> dict[str, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return {"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
