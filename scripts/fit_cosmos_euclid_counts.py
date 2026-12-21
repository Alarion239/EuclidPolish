#!/usr/bin/env python3
"""Fit one smooth analytical galaxy population to COSMOS and Euclid.

The latent distribution is an evolving Schechter intensity in redshift and
F814W absolute-like magnitude, multiplied by a lognormal physical-size
distribution.  COSMOS constrains the latent redshift and size relations;
Euclid constrains the projection through a photometric response, a
resolution-limited size response, and surface-brightness-dependent
completeness.  No TNG catalogue or image is read by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.environ.setdefault(
    "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "euclid_mpl_cache")
)

import numpy as np

from euclid_polish.config import Config
from euclid_polish.io.checksums import file_sha256
from euclid_polish_lab.io.atomic import write_text
from euclid_polish_lab.population.joint_galaxy import (
    COSMOS_AREA_ARCMIN2,
    COSMOS_FIT_MAG_MAX,
    COSMOS_FIT_MAG_MIN,
    COSMOS_FIT_Z_MAX,
    COSMOS_FIT_Z_MIN,
    fit_payload,
    fit_physical_conditionals,
    fit_phz_redshift_correction,
    read_cosmos_population,
    read_euclid_population,
    read_phz_population,
    validate_physical_conditionals,
)
from euclid_polish_lab.population.joint_galaxy.cross_validation import cross_validate_euclid_response
from euclid_polish_lab.population.joint_galaxy.diagnostics import fit_diagnostics
from euclid_polish_lab.population.joint_galaxy.fit_quality import (
    fit_quality,
    parameter_rows,
    redshift_checks,
)
from euclid_polish_lab.population.joint_galaxy.grids import EUCLID_UNRESOLVED_RADIUS_ARCSEC
from euclid_polish_lab.population.joint_galaxy.survey_fit import fit_surveys
from euclid_polish_lab.population.survey.galaxy_counts import (
    read_q1_galaxy_aperture_counts,
    read_q1_galaxy_aperture_fit,
)
from euclid_polish_lab.visualization import joint_population_fit as figures

# Every default resolves under Config.DATA_DIR, so EUCLID_POLISH_DATA_DIR moves
# inputs and outputs together and the fit lands where its consumers read it.
DEFAULT_COSMOS = Config.COSMOS_POPULATION_PRIOR_PATH
DEFAULT_EUCLID = Config.EUCLID_POPULATION_CATALOG_PATH
DEFAULT_EUCLID_META = Config.EUCLID_POPULATION_META_PATH
DEFAULT_EUCLID_PHZ_PDF = Config.EUCLID_PHZ_PDF_PATH
DEFAULT_OUTPUT_DIR = os.path.dirname(Config.JOINT_GALAXY_POPULATION_FIT_PATH)
OUTPUT_JSON = os.path.basename(Config.JOINT_GALAXY_POPULATION_FIT_PATH)
#: File names of the figures, under the names that the JSON file gives them.
OUTPUT_FIGURES = {
    "overview_png": "joint_population_fit.png",
    "joint_planes_png": "joint_population_joint_planes.png",
    "parameters_png": "joint_population_parameters.png",
    "cross_validation_png": "joint_population_cross_validation.png",
    "core_marginals_png": "joint_population_core_marginals.png",
}

METHOD = {
    "name": "flexibly evolving Schechter x lognormal size joint survey fit",
    "version": 6,
    "cosmology": "Planck15",
    "cosmos_fit_window": {
        "magnitude": [COSMOS_FIT_MAG_MIN, COSMOS_FIT_MAG_MAX],
        "redshift": [COSMOS_FIT_Z_MIN, COSMOS_FIT_Z_MAX],
    },
    "euclid_response": (
        "affine F814W-to-true-VIS transfer with fitted intrinsic Gaussian "
        "scatter fitted and frozen using VIS<24 counts; Gaussian VIS "
        "measurement noise in flux space using the robust catalogue aperture-"
        "flux error; quadrature size "
        "scale plus resolution floor; logistic completeness in VIS "
        "magnitude and derived mean surface brightness; exact MER radii "
        "below 0.10 arcsec are replaced by a left-censoring event"
    ),
    "tng_draw_target": (
        "latent population times Euclid field normalization, transformed "
        "to true VIS with intrinsic scatter only; no measurement error, "
        "MER size response, completeness, or censoring"
    ),
    "tng_draw_window": [18.0, 30.0],
    "count_covariance": (
        "negative-binomial fractional scatter fitted after the Poisson "
        "mean; Var(N)=mu+(tau*mu)^2"
    ),
    "validation": (
        "four folds across twelve cached Euclid cones using the same "
        "left-censored radius likelihood, plus a four-fold PHZ "
        "redshift-magnitude correction and fixed-seed physical sampler check"
    ),
}


def _read_euclid_meta(path: Path, phz_pdf: Path) -> dict[str, Any]:
    """The sidecar of the Euclid census, checked to have an area and to describe the PDF file."""
    meta = json.loads(path.read_text())
    if float(meta["area_arcmin2"]) <= 0.0:
        raise ValueError(f"No positive area_arcmin2 in {path}")
    expected = str(meta.get("phz_pdf_sha256") or "")
    if len(expected) != 64:
        raise ValueError("Euclid cache metadata has no PHZ PDF checksum")
    if file_sha256(phz_pdf) != expected:
        raise ValueError(
            "PHZ PDF checksum mismatch; the existing fit and active calibration "
            "were preserved"
        )
    return meta


def _fingerprint(paths: list[Path]) -> str:
    """Digest of the method and of the name and content of every input."""
    digest = hashlib.sha256()
    digest.update(json.dumps(METHOD, sort_keys=True).encode("utf-8"))
    for path in paths:
        digest.update(str(path).encode("utf-8"))
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Fit the population, draw the figures unless ``--no-plot``, write the JSON file and return it."""
    inputs = {
        "cosmos_population_npz": Path(args.cosmos),
        "euclid_catalog_csv": Path(args.euclid),
        "euclid_meta_json": Path(args.euclid_meta),
        "euclid_phz_pdf_npz": Path(args.euclid_phz_pdf),
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = _read_euclid_meta(inputs["euclid_meta_json"], inputs["euclid_phz_pdf_npz"])
    cosmos = read_cosmos_population(inputs["cosmos_population_npz"])
    euclid = read_euclid_population(
        inputs["euclid_catalog_csv"],
        maximum_spurious_probability=args.maximum_spurious_probability,
    )
    phz = read_phz_population(inputs["euclid_catalog_csv"], inputs["euclid_phz_pdf_npz"])

    fit = fit_surveys(cosmos, euclid, float(meta["area_arcmin2"]))
    redshift_correction = fit_phz_redshift_correction(fit.draw, phz)
    conditionals = fit_physical_conditionals(cosmos, phz, fit.response)
    monte_carlo = validate_physical_conditionals(fit.draw, redshift_correction, conditionals)
    cross_validation = cross_validate_euclid_response(fit.cube, euclid, fit.euclid_area_arcmin2)
    quality = fit_quality(
        fit, cross_validation, redshift_checks(meta, redshift_correction, conditionals, monte_carlo))

    payload: dict[str, Any] = {
        "version": 3,
        "kind": "joint_intrinsic_galaxy_population",
        "fingerprint": _fingerprint(list(inputs.values())),
        "method": METHOD,
        "interpretation": (
            "One latent smooth galaxy distribution is observed through two "
            "survey responses. COSMOS constrains redshift, luminosity and "
            "physical-size evolution; Euclid constrains the projected VIS "
            "magnitude-size distribution and its selection. No TNG data enter."
        ),
        "inputs": {
            **{name: str(path) for name, path in inputs.items()},
            **_input_counts(cosmos, euclid, meta),
        },
        "model": {
            "luminosity_function": fit_payload(fit.luminosity),
            "size_relation": fit_payload(fit.size),
            "euclid_response": fit_payload(fit.response),
        },
        "phz_redshift_correction": redshift_correction,
        "physical_conditionals": conditionals,
        "phz_inputs": _phz_inputs(phz, meta),
        "phz_quality_gates": quality["phz_quality_gates"],
        "phz_monte_carlo": monte_carlo,
        "parameters": parameter_rows(fit),
        "fit_quality": quality,
        "diagnostics": fit_diagnostics(fit, cosmos, euclid),
        "cross_validation": cross_validation,
        "outputs": {name: str(output_dir / file) for name, file in OUTPUT_FIGURES.items()},
        "generation_status": (
            "pre-observation TNG draw target is defined and plotted; this "
            "artifact does not yet select or render TNG galaxies"
        ),
    }
    if not args.no_plot:
        _save_figures(payload)
    write_text(output_dir / OUTPUT_JSON, json.dumps(payload, indent=2, sort_keys=True))
    return payload


def _input_counts(
    cosmos: dict[str, np.ndarray], euclid: dict[str, Any], meta: dict[str, Any],
) -> dict[str, Any]:
    """How many galaxies entered, how they were weighted, and how many rows were refused."""
    weight = np.asarray(euclid["weight"])
    unresolved = np.asarray(euclid["radius_arcsec"]) < EUCLID_UNRESOLVED_RADIUS_ARCSEC
    return {
        "cosmos_area_arcmin2": COSMOS_AREA_ARCMIN2,
        "cosmos_population_rows": int(len(cosmos["magnitude"])),
        "cosmos_measured_size_rows": int(np.sum(cosmos["has_radius"])),
        "euclid_area_arcmin2": float(meta["area_arcmin2"]),
        "euclid_cone_count": int(meta.get("cone_count", 1)),
        "euclid_catalog_rows": int(euclid["catalog_rows"]),
        "euclid_expected_galaxies_with_sizes": float(np.sum(weight)),
        "euclid_unresolved_radius_policy": "left_censor",
        "euclid_unresolved_radius_arcsec": EUCLID_UNRESOLVED_RADIUS_ARCSEC,
        "euclid_unresolved_weighted_galaxies": float(np.sum(weight[unresolved])),
        "classification_weighting": euclid["classification_weighting"],
        "size_estimator": euclid["size_estimator"],
        **{name: int(euclid[name]) for name in (
            "missing_probability_rows", "invalid_probability_rows", "missing_size_rows",
            "missing_magnitude_error_rows",
        )},
    }


def _phz_inputs(phz: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    source = meta.get("phz_pdf_source", "archive_full_pdf")
    return {
        "coverage": dict(meta.get("phz_coverage") or {}),
        "pdf_rows": int(np.sum(np.asarray(phz["has_pdf"], dtype=bool))),
        "pdf_source": source,
        "pdf_activation_eligible": bool(meta.get("phz_pdf_activation_eligible", True)),
        "qso_probability_treatment": "diagnostic_only_not_renormalized",
        "full_pdf_compaction": (
            "601-point PDF rebinned to LF_Z_EDGES"
            if source != "summary_reconstruction"
            else "diagnostic Gaussian mixture reconstructed from cached PHZ modes"
        ),
    }


def _save_figures(payload: dict[str, Any]) -> None:
    diagnostics = payload["diagnostics"]
    path = {name: Path(file) for name, file in payload["outputs"].items()}
    brightness = figures.BrightnessCurve.from_artifacts(
        read_q1_galaxy_aperture_counts(), read_q1_galaxy_aperture_fit())
    figures.save_overview(path["overview_png"], diagnostics, brightness)
    figures.save_joint_planes(path["joint_planes_png"], diagnostics["joint_planes"])
    figures.save_parameter_table(path["parameters_png"], payload["parameters"], payload["fit_quality"])
    figures.save_cross_validation(path["cross_validation_png"], payload["cross_validation"]["folds"])
    figures.save_core_marginals(path["core_marginals_png"], diagnostics, brightness)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cosmos", default=DEFAULT_COSMOS)
    parser.add_argument("--euclid", default=DEFAULT_EUCLID)
    parser.add_argument("--euclid-meta", default=DEFAULT_EUCLID_META)
    parser.add_argument("--euclid-phz-pdf", default=DEFAULT_EUCLID_PHZ_PDF)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--maximum-spurious-probability", type=float, default=0.5)
    parser.add_argument("--no-plot", action="store_true")
    return parser


def main() -> None:
    payload = run(build_parser().parse_args())
    quality = payload["fit_quality"]
    print(f"Wrote {Path(payload['outputs']['overview_png']).parent / OUTPUT_JSON}")
    print(
        "COSMOS reduced deviance "
        f"{quality['cosmos_reduced_poisson_deviance']:.3f} Poisson / "
        f"{quality['cosmos_reduced_negative_binomial_deviance']:.3f} "
        "overdispersed; "
        "Euclid reduced deviance "
        f"{quality['euclid_reduced_poisson_deviance']:.3f}; "
        "held-out Euclid "
        f"{quality['euclid_cross_validated_reduced_poisson_deviance']:.3f}"
    )
    for warning in quality["warnings"]:
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()
