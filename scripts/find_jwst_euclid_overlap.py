#!/usr/bin/env python
"""Discover public JWST imaging observations overlapping Euclid mosaics.

The first pass queries the public Euclid ``sedm.mosaic_product`` table for VIS
mosaic centres, then uses MAST cone searches to find nearby JWST observations.
When MAST returns an ``s_region`` polygon, the script sends that polygon back
to the Euclid archive and uses ``mosaic_product.fov`` for an exact archive-side
footprint intersection.  Results and intermediate responses are cached so a
retry does not repeat completed archive queries.

No FITS images are downloaded by this script.  It writes a CSV and a JSON
manifest containing observation IDs, instruments, filters, URLs, footprints,
and the Euclid tile(s) that intersect each JWST observation.

Usage::

    python scripts/find_jwst_euclid_overlap.py
    python scripts/find_jwst_euclid_overlap.py --refresh
    python scripts/find_jwst_euclid_overlap.py --jwst-archive esa --out data/jwst_euclid_overlap/esa.csv

The repository's ``EuclidPolishEnv`` contains the optional archive clients::

    conda run -n EuclidPolishEnv python scripts/find_jwst_euclid_overlap.py

The default backend is MAST.  ``astroquery.esa.jwst`` is also supported with
``--jwst-archive esa``; ``both`` runs both services and keeps the backend in
the output key.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from euclid_polish_lab.catalog.jwst_overlap import (
    discover,
    distance_deg,
    is_direct_imaging,
    polygon_from_s_region,
    write_csv,
    write_json,
)

# The names these functions had when they lived in this file.
_distance_deg, _is_direct_imaging = distance_deg, is_direct_imaging
_polygon_from_s_region, _write_csv = polygon_from_s_region, write_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("data/jwst_euclid_overlap"),
        help="cache directory for archive responses (default: %(default)s)",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="CSV output path (default: <cache-dir>/overlap.csv)",
    )
    parser.add_argument(
        "--json", dest="json_path", type=Path, default=None,
        help="JSON manifest path (default: <cache-dir>/overlap.json)",
    )
    parser.add_argument(
        "--radius-deg", type=float, default=0.55,
        help="candidate cone radius around each Euclid tile centre (default: %(default)s)",
    )
    parser.add_argument(
        "--max-cone-deg", type=float, default=3.0,
        help="maximum field-level archive cone radius before splitting (default: %(default)s)",
    )
    parser.add_argument(
        "--scope-start", type=int, default=0,
        help="zero-based query-scope index to start at (default: %(default)s)",
    )
    parser.add_argument(
        "--scope-limit", type=int, default=None,
        help="process at most this many query scopes (default: all)",
    )
    parser.add_argument(
        "--jwst-archive", choices=("mast", "esa", "both"), default="mast",
        help="JWST metadata service to query (default: %(default)s)",
    )
    parser.add_argument(
        "--include-nonpublic", action="store_true",
        help="include JWST rows not marked PUBLIC by the archive",
    )
    parser.add_argument(
        "--refresh", action="store_true",
        help="ignore cached archive responses and query again",
    )
    args = parser.parse_args(argv)
    if args.radius_deg <= 0 or args.max_cone_deg <= 0:
        parser.error("--radius-deg and --max-cone-deg must be positive")
    if args.max_cone_deg <= args.radius_deg:
        parser.error("--max-cone-deg must exceed --radius-deg")
    if args.scope_start < 0 or (args.scope_limit is not None and args.scope_limit <= 0):
        parser.error("--scope-start must be nonnegative and --scope-limit must be positive")

    out_csv = args.out or args.cache_dir / "overlap.csv"
    out_json = args.json_path or args.cache_dir / "overlap.json"
    rows, manifest = discover(
        cache_dir=args.cache_dir,
        radius_deg=args.radius_deg,
        jwst_archive=args.jwst_archive,
        refresh=args.refresh,
        public_only=not args.include_nonpublic,
        max_cone_deg=args.max_cone_deg,
        scope_start=args.scope_start,
        scope_limit=args.scope_limit,
        log=print,
    )
    write_csv(out_csv, rows)
    write_json(out_json, {"manifest": manifest, "rows": rows})
    print(f"Wrote {len(rows)} overlap rows to {out_csv}")
    print(f"Wrote manifest to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
