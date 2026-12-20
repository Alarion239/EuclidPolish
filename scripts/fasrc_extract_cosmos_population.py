#!/usr/bin/env python3
"""Extract a compact, generation-ready population prior from COSMOS2025.

This script is intended to run on FASRC beside the 10-GB COSMOS2025 v1.1
master FITS.  It deliberately keeps two selections separate:

``population``
    Classified galaxies with a valid photo-z and total HST/F814W model
    magnitude.  This broad sample defines the *latent number counts*; it does
    not require a successful bulge+disk fit and retains blends.

``generator_ready``
    Population rows with clean flags, no blend flag, a viable B+D fit, and
    finite B+D photometry in HST F814W and UltraVISTA Y/J/H.  This is the
    subset from which morphology conditionals may safely be learned.  The
    catalogue B+D chi-square is retained as a diagnostic, but is not cut at a
    fixed value because its scale is strongly signal-to-noise dependent.

The separation is important: applying morphology-fit or Euclid-detection cuts
to the number-count target would manufacture a faint-end turnover.

Outputs
-------
``cosmos2025_population_prior.npz``
    One row per population galaxy with photo-z, physical properties,
    HST/UltraVISTA photometry, morphology, and selection flags.
``cosmos2025_number_counts.csv``
    Differential and cumulative F814W counts for the broad, clean, isolated,
    and generator-ready selections.  Counts use the supplied survey area and
    are raw catalog counts, not completeness corrected.
``cosmos2025_population_summary.json``
    Provenance, selection definitions, row counts, and robust percentiles.
``cosmos2025_schema.json``
    Full HDU/column inventory plus the columns consumed by this extraction.
``cosmos2025_population_diagnostics.png``
    Number-count, redshift, mass, size, and morphology diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import tempfile
from datetime import UTC, datetime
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
from euclid_polish.io.atomic import temporary_sibling, write_json, write_text
from euclid_polish.population.cosmos2025.columns import read_cosmos_columns
from euclid_polish.population.cosmos2025.population import (
    CosmosPopulation,
    number_counts,
    summarize_population,
)
from euclid_polish.population.cosmos2025.selections import SELECTION_DEFINITIONS
from euclid_polish.visualization.cosmos_population import save_cosmos_population_figure

DEFAULT_AREA_DEG2 = 0.54
DEFAULT_OUTPUT_DIR = os.path.join(
    Config.DATA_DIR, "population_comparison", "cosmos2025"
)
#: File names, under the names that the summary gives them.
OUTPUTS = {
    "prior_npz": "cosmos2025_population_prior.npz",
    "number_counts_csv": "cosmos2025_number_counts.csv",
    "summary_json": "cosmos2025_population_summary.json",
    "schema_json": "cosmos2025_schema.json",
    "diagnostics_png": "cosmos2025_population_diagnostics.png",
}


def extract_catalog(
    catalog_path: str,
    output_dir: str,
    *,
    area_deg2: float = DEFAULT_AREA_DEG2,
) -> dict[str, Any]:
    """Write the five output files of the catalog and return the summary."""
    source = Path(catalog_path).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise FileNotFoundError(f"COSMOS2025 catalog not found: {source}")
    if area_deg2 <= 0.0:
        raise ValueError("area_deg2 must be positive")
    area_arcmin2 = area_deg2 * 3600.0

    print(f"[cosmos-prior] opening {source} ({source.stat().st_size / 1e9:.2f} GB)")
    columns = read_cosmos_columns(source)
    population = CosmosPopulation.from_columns(columns)
    rows = number_counts(population.galaxies["mag_hst_f814w"], population.selections, area_arcmin2)
    outputs = {name: out / file for name, file in OUTPUTS.items()}
    summary = {
        "created_utc": datetime.now(UTC).isoformat(),
        "source": _describe_source(source, columns.row_count),
        "normalization": {
            "area_deg2": float(area_deg2),
            "area_arcmin2": float(area_arcmin2),
            "completeness_correction": "none",
            "warning": (
                "Raw NIRCam-selected catalog counts. Treat a faint-end "
                "turnover as selection/completeness until injection-recovery "
                "completeness is supplied."
            ),
        },
        "selection_definitions": SELECTION_DEFINITIONS,
        **summarize_population(population, rows, area_arcmin2),
        "outputs": {name: str(path) for name, path in outputs.items()},
        "consumed_columns": columns.schema["consumed_columns"],
    }

    _write_rows(outputs["number_counts_csv"], rows)
    _write_arrays(outputs["prior_npz"], population.galaxies)
    for name, document in (("summary_json", summary), ("schema_json", columns.schema)):
        write_json(outputs[name], document, indent=2, sort_keys=True, allow_nan=False)
    with temporary_sibling(outputs["diagnostics_png"]) as temporary:
        save_cosmos_population_figure(temporary, population.galaxies, population.selections, rows)
        os.replace(temporary, outputs["diagnostics_png"])

    counts = summary["counts"]
    print(
        "[cosmos-prior] "
        f"population={counts['population']:,} "
        f"clean={counts['clean']:,} "
        f"generator_ready={counts['generator_ready']:,}"
    )
    print(
        "[cosmos-prior] raw clean count peak at "
        f"m_F814W={counts['raw_clean_differential_peak_mag']:.3g}; "
        "no completeness correction applied"
    )
    print(f"[cosmos-prior] outputs -> {out}")
    return summary


def _describe_source(path: Path, rows: int) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "mtime_utc": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
        "rows": rows,
        "catalog": "COSMOS2025 v1.1 / COSMOS-Web",
    }


def _write_rows(path: Path, rows: list[dict[str, float | int]]) -> None:
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_text(path, text.getvalue())


def _write_arrays(path: Path, arrays: dict[str, np.ndarray]) -> None:
    with temporary_sibling(path) as temporary:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)  # pyright: ignore[reportArgumentType]  # no array is named allow_pickle
        os.replace(temporary, path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--catalog",
        default=Config.COSMOS2025_CATALOG_PATH,
        help="COSMOS2025 master FITS path.",
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the compact prior and diagnostics.",
    )
    parser.add_argument(
        "--area-deg2",
        type=float,
        default=DEFAULT_AREA_DEG2,
        help="Effective catalog area for density normalization (default 0.54).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    extract_catalog(
        args.catalog,
        args.out_dir,
        area_deg2=args.area_deg2,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
