"""Standalone scientific report; figures and results require no web application."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from euclid_polish.io.checksums import file_sha256

from . import sections
from .archive import read_json, save_json, utc_now
from .conclusions import LIMITATIONS, recommendations
from .diagnostics import (
    exposure_summary,
    is_complete,
    mer_associations,
    pointing_diagnostics,
    stress_rms_range,
)
from .page import CLOSING, OPENING


def _complete_summary(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """The saved summary with the statistics over pointings and the provenance of this report."""
    summary = read_json(root / "summary.json")
    mer = summary["mer_measurements"]
    differences = summary.get("exposure_measurements", [])
    summary["exposure_pointing_diagnostics"] = pointing_diagnostics(differences)
    if (root / "validation.json").exists():
        summary["implementation_validation"] = read_json(root / "validation.json")
    summary["mer_descriptive_associations"] = mer_associations(mer)
    summary["exposure_pointing_summary"] = exposure_summary(differences)
    summary["stress_rms_range_diagnostics"] = stress_rms_range(root, mer)
    summary["assessment_complete"] = is_complete(manifest, mer, differences)
    summary["completion_definition"] = (
        "Four-band measurements, all selected cases audited, examples reproduced, limits explicitly "
        "recorded; scientific agreement not required"
    )
    summary["report_generated_at"] = utc_now()
    summary["report_manifest_sha256"] = file_sha256(root / "manifest.json")
    summary["implementation_sha256"] = {p.name: file_sha256(p) for p in Path(__file__).parent.glob("*.py")}
    summary["limitations"] = list(LIMITATIONS)
    summary["recommendations"] = recommendations(mer)
    return summary


def _page(root: Path, manifest: dict[str, Any], summary: dict[str, Any]) -> str:
    exposures = root / "exposures.json"
    parts = [
        *OPENING,
        *sections.introduction(summary),
        *sections.four_band_comparison(summary),
        *sections.exposure_differences(summary["exposure_pointing_summary"]),
        *sections.residual_diagnostics(summary["exposure_pointing_diagnostics"]),
        *sections.validation_sampling(manifest.get("validation_selection", [])),
        *sections.saved_examples(summary),
        *sections.mer_panels(root, manifest, summary["mer_measurements"]),
        *sections.difference_panels(root, summary.get("exposure_measurements", [])),
        *sections.median_predictions(summary.get("mer_predictions", [])),
        *sections.limits(summary["limitations"], read_json(exposures) if exposures.exists() else None),
        *sections.provenance(summary, manifest),
        *sections.advice(summary["recommendations"]),
        CLOSING,
    ]
    return "\n".join(parts)


def build_report(root: str | Path) -> Path:
    """Write ``report.html`` with its figures, and the summary and checksums behind it.

    Parameters
    ----------
    root : path
        Directory of the assessment, after the MER and the exposure measurements.

    Returns
    -------
    Path
        The report.
    """
    root = Path(root)
    (root / "figures").mkdir(exist_ok=True)
    manifest = read_json(root / "manifest.json")
    summary = _complete_summary(root, manifest)
    save_json(root / "summary.json", summary)
    path = root / "report.html"
    path.write_text(_page(root, manifest, summary))
    save_json(
        root / "report_manifest.json",
        {
            "schema_version": 1,
            "generated_at": utc_now(),
            "report_sha256": file_sha256(path),
            "summary_sha256": file_sha256(root / "summary.json"),
            "figures": {p.name: file_sha256(p) for p in (root / "figures").glob("*.png")},
            "measurement_status_counts": dict(
                Counter(r["status"] for r in summary.get("exposure_measurements", []))
            ),
        },
    )
    return path
