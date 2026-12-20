"""Golden run of ``scripts/fit_cosmos_euclid_counts.py`` on a small made-up COSMOS and Euclid sample.

Rewrite the reference with ``python -m tests.golden.make_joint_population_fit_golden``, and only when a
change is intended.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from scripts import fit_cosmos_euclid_counts as program
from tests.golden.json_facts import summary, without_volatile
from tests.golden.store import environment

REFERENCE = Path(__file__).with_name("joint_population_fit.json")
_COSMOS_ROWS = 6000
_EUCLID_ROWS = 4000


def write_cosmos(path: Path) -> None:
    """Galaxies whose counts rise and whose sizes fall toward faint magnitudes."""
    rng = np.random.default_rng(11)
    magnitude = 29.0 - rng.exponential(2.2, _COSMOS_ROWS)
    redshift = np.clip(rng.gamma(2.0, 0.55, _COSMOS_ROWS), 0.06, 5.4)
    radius = 10 ** (rng.normal(0.0, 0.2, _COSMOS_ROWS) - 0.05 * (magnitude - 24.0) - 0.5)
    radius[::9] = np.nan
    activity = np.where(rng.random(_COSMOS_ROWS) < 0.2, -11.6, -9.4) + rng.normal(0.0, 0.2, _COSMOS_ROWS)
    np.savez(path, mag_hst_f814w=magnitude, z_phot=redshift, re_combined_arcsec=radius,
             logssfr_lephare=activity, logmass_lephare=rng.normal(9.6, 0.7, _COSMOS_ROWS))


def write_euclid(catalog: Path, pdf: Path, meta: Path) -> None:
    """Twelve cones of measured galaxies, a few rows that the readers refuse, and their redshift PDFs."""
    rng = np.random.default_rng(12)
    magnitude = 26.5 - rng.exponential(1.8, _EUCLID_ROWS)
    flux = 10 ** (-0.4 * (magnitude - 23.9))
    radius = 10 ** (rng.normal(0.0, 0.25, _EUCLID_ROWS) - 0.04 * (magnitude - 24.0) - 0.6)
    mass = rng.normal(9.7, 0.6, _EUCLID_ROWS)
    rate = mass + np.where(rng.random(_EUCLID_ROWS) < 0.2, -11.4, -9.5)
    columns: dict[str, Any] = {
        "object_id": np.arange(_EUCLID_ROWS) + 1, "cone_index": np.arange(_EUCLID_ROWS) % 12,
        "mag_vis": magnitude, "spurious_prob": rng.uniform(0.0, 0.55, _EUCLID_ROWS),
        "point_like_prob": rng.beta(0.6, 4.0, _EUCLID_ROWS), "semimajor_axis": radius / 0.1,
        "ellipticity": rng.uniform(0.0, 0.6, _EUCLID_ROWS), "flux_vis_aper_uJy": flux,
        "fluxerr_vis_aper_uJy": rng.uniform(0.04, 0.09, _EUCLID_ROWS),
        "phz_gal_prob": rng.beta(6.0, 1.0, _EUCLID_ROWS), "phz_qso_prob": np.full(_EUCLID_ROWS, 0.01),
        "phz_pp_median_redshift": rng.uniform(0.1, 3.0, _EUCLID_ROWS),
        "phz_phys_flags": np.zeros(_EUCLID_ROWS), "phz_phys_quality_flag": np.zeros(_EUCLID_ROWS),
    }
    for name, spread, value in (("stellarmass", 0.2, mass), ("sfr", 0.3, rate), ("sfhage", 0.3, mass - 1.0)):
        columns |= {f"phz_pp_median_{name}": value, f"phz_pp_{name}_p16": value - spread,
                    f"phz_pp_{name}_p84": value + spread}
    rows = [dict(zip(columns, values, strict=True)) for values in zip(*columns.values(), strict=True)]
    rows[5]["point_like_prob"] = ""
    rows[6]["semimajor_axis"] = "bad"
    rows[7]["fluxerr_vis_aper_uJy"] = ""
    with catalog.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(columns))
        writer.writeheader()
        writer.writerows(rows)
    edges = np.linspace(0.05, 5.5, 23)
    centers = 0.5 * (edges[:-1] + edges[1:])
    peak = np.clip(rng.gamma(2.0, 0.5, _EUCLID_ROWS // 2), 0.1, 5.0)
    probability = np.exp(-0.5 * ((centers[None, :] - peak[:, None]) / 0.3) ** 2)
    probability /= probability.sum(axis=1, keepdims=True)
    np.savez(pdf, object_id=np.arange(_EUCLID_ROWS // 2).astype(str), probability=probability, z_edges=edges)
    meta.write_text(json.dumps({
        "area_arcmin2": 240.0, "cone_count": 12, "phz_pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "phz_coverage": {"classification_fraction": 0.95, "valid_pdf_fraction": 0.5,
                         "valid_physical_fraction": 0.4},
        "phz_quality": {"all_retained_pdfs_normalized": True},
    }))


def record(folder: Path) -> dict[str, Any]:
    """Fit the sample in ``folder`` without figures; return the file that the program wrote."""
    write_cosmos(folder / "cosmos.npz")
    write_euclid(folder / "euclid.csv", folder / "pdf.npz", folder / "meta.json")
    program.run(program.build_parser().parse_args([
        "--cosmos", str(folder / "cosmos.npz"), "--euclid", str(folder / "euclid.csv"),
        "--euclid-meta", str(folder / "meta.json"), "--euclid-phz-pdf", str(folder / "pdf.npz"),
        "--output-dir", str(folder / "fit"), "--no-plot",
    ]))
    return json.loads((folder / "fit" / program.OUTPUT_JSON).read_text())


def describe(payload: dict[str, Any], folder: Path) -> dict[str, Any]:
    """A digest for this platform, the texts, and a summary of the numbers for every platform."""
    payload = {key: value for key, value in payload.items() if key != "fingerprint"}
    plain = without_volatile(payload, os.path.realpath(folder))
    return {
        "sha256": hashlib.sha256(json.dumps(plain, sort_keys=True).encode()).hexdigest(),
        "method": plain["method"],
        "warnings": plain["fit_quality"]["warnings"],
        "gates": plain["phz_quality_gates"],
        "outputs": plain["outputs"],
        "summary": {key: summary(value) for key, value in plain.items()},
        "diagnostics": {key: summary(value) for key, value in plain["diagnostics"].items()},
    }


def main() -> None:
    """Rewrite the reference file."""
    with tempfile.TemporaryDirectory() as parent:
        folder = Path(os.path.realpath(parent))
        document = {"environment": environment(), "fit": describe(record(folder), folder)}
    REFERENCE.write_text(json.dumps(document, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    print(f"wrote {REFERENCE}")


if __name__ == "__main__":
    main()
