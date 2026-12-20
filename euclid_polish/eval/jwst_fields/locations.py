"""Sky locations with JWST imaging over Euclid: the rows of the overlap table, grouped by position."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from astropy.io import fits

from euclid_polish.catalog.jwst_overlap import overlap_root
from euclid_polish.eval.real_tiles import pairs
from euclid_polish.image.wcs import angular_separation_arcsec
from euclid_polish.io.archive_values import jsonable, number_of, safe_name, text_of

_JWST_FILTER = re.compile(r"(?:^|[-_])((?:f|F)\d{3,4}[a-zA-Z0-9]*)")
_OVERLAP_FILENAMES = (
    "esa.csv",
    "mast.csv",
    "overlap.csv",
    "esa_partial.csv",
    "mast_partial.csv",
)


def coverage_scan_path() -> Path:
    return overlap_root() / "euclid_coverage_scan.json"


def field_id(archive: str, tile_index: str, observation_id: str, size_arcsec: float) -> str:
    """Build a stable path-safe id for one archive pair and cutout size."""
    size_token = f"{size_arcsec:.1f}".rstrip("0").rstrip(".").replace(".", "p")
    base = f"{safe_name(archive)}-{safe_name(tile_index)}-{safe_name(observation_id)}-s{size_token}"
    if len(base) <= 180:
        return base
    digest = hashlib.sha256(base.encode("utf-8")).hexdigest()[:12]
    return f"{safe_name(archive)}-{safe_name(tile_index)}-{digest}-s{size_token}"


def location_id(ra: float, dec: float, size_arcsec: float) -> str:
    """Stable id for one sky location, irrespective of its JWST products."""
    size_token = f"{size_arcsec:.1f}".rstrip("0").rstrip(".").replace(".", "p")
    return f"location-ra{ra:.7f}-dec{dec:.7f}-s{size_token}".replace("+", "p")


def jwst_filter_name(row: Mapping[str, Any]) -> str:
    """Extract a human band name from discovery metadata or the product id."""
    for value in (row.get("jwst_filters"), row.get("jwst_observation_id")):
        text = text_of(value)
        match = _JWST_FILTER.search(text)
        if match:
            return match.group(1).upper()
    return ""


def jwst_header_filter(header: fits.Header, fallback: str = "JWST") -> str:
    """Prefer the actual archive filter/pupil once a JWST FITS is downloaded."""
    for value in (header.get("FILTER"), header.get("PUPIL")):
        match = _JWST_FILTER.search(text_of(value))
        if match:
            return match.group(1).upper()
    return fallback


def field_coordinates(row: Mapping[str, Any]) -> tuple[float | None, float | None]:
    """Use the JWST footprint center, falling back to the Euclid tile center."""
    ra = number_of(row.get("jwst_ra_deg")) or number_of(row.get("euclid_ra_deg"))
    dec = number_of(row.get("jwst_dec_deg")) or number_of(row.get("euclid_dec_deg"))
    return ra, dec


def _normalise_row(row: Mapping[str, Any], archive: str | None = None) -> dict[str, Any]:
    result = {str(key): jsonable(value) for key, value in row.items()}
    result["jwst_archive"] = text_of(result.get("jwst_archive") or archive or "esa").lower()
    result["euclid_tile_index"] = text_of(result.get("euclid_tile_index"))
    result["jwst_observation_id"] = text_of(
        result.get("jwst_observation_id") or result.get("jwst_obsid")
    )
    return result


def _coverage_key(ra: float, dec: float) -> str:
    return f"{ra:.7f},{dec:.7f}"


def _load_coverage_scan() -> dict[str, Any]:
    path = coverage_scan_path()
    if not path.exists():
        return {"version": 2, "results": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"version": 2, "results": {}}
    if (
        not isinstance(payload, dict)
        or payload.get("version") != 2
        or not isinstance(payload.get("results"), dict)
    ):
        # Version 1 only tested catalog footprints.  It must not be reused as
        # evidence that a real cutout contains usable VIS pixels.
        return {"version": 2, "results": {}}
    return payload


def _coverage_scan_summary(
    scan: Mapping[str, Any], unique_count: int, keys: Iterable[str] | None = None,
) -> dict[str, Any]:
    results = scan.get("results", {})
    if not isinstance(results, Mapping):
        results = {}
    values = (
        [results[key] for key in keys if key in results]
        if keys is not None
        else list(results.values())
    )
    counts = {
        "covered_count": sum(
            result.get("status") == "covered"
            for result in values
            if isinstance(result, Mapping)
        ),
        "not_covered_count": sum(
            result.get("status") == "not_covered"
            for result in values
            if isinstance(result, Mapping)
        ),
        "error_count": sum(
            result.get("status") == "error"
            for result in values
            if isinstance(result, Mapping)
        ),
    }
    return {
        "checked_count": counts["covered_count"] + counts["not_covered_count"] + counts["error_count"],
        "unique_count": unique_count,
        **counts,
        "updated_utc": text_of(scan.get("updated_utc")),
    }


def _coverage_for_row(row: Mapping[str, Any], scan: Mapping[str, Any]) -> Mapping[str, Any] | None:
    ra, dec = field_coordinates(row)
    if ra is None or dec is None:
        return None
    results = scan.get("results", {})
    result = results.get(_coverage_key(ra, dec)) if isinstance(results, Mapping) else None
    return result if isinstance(result, Mapping) else None


def overlap_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load cached discovery rows and a small source-status summary."""
    root = overlap_root()
    coverage_scan = _load_coverage_scan()
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    sources: list[str] = []
    for filename in _OVERLAP_FILENAMES:
        path = root / filename
        if not path.exists():
            continue
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                for raw in reader:
                    row = _normalise_row(raw)
                    key = (
                        row["jwst_archive"],
                        row["euclid_tile_index"],
                        row["jwst_observation_id"],
                    )
                    if all(key):
                        rows.setdefault(key, row)
            sources.append(filename)
        except (OSError, csv.Error):
            continue

    manifest: dict[str, Any] = {}
    for name in ("esa_partial.json", "mast_partial.json", "overlap.json", "esa.json", "mast.json"):
        path = root / name
        if not path.exists():
            continue
        try:
            candidate = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(candidate, dict):
            manifest = candidate
            break

    output = []
    for row in rows.values():
        identifier = field_id(
            row["jwst_archive"], row["euclid_tile_index"], row["jwst_observation_id"], 30.0,
        )
        row = dict(row)
        row["field_id"] = identifier
        coverage = _coverage_for_row(row, coverage_scan)
        row["euclid_coverage_status"] = text_of(coverage.get("status")) if coverage else "unchecked"
        row["euclid_coverage_tile_count"] = int(coverage.get("tile_count", 0)) if coverage else 0
        row["euclid_coverage_error"] = text_of(coverage.get("error")) if coverage else ""
        manifest_path = pairs.pair_root() / identifier / "manifest.json"
        row["available"] = False
        if manifest_path.exists():
            try:
                cached_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                cached_manifest = None
            row["available"] = (
                isinstance(cached_manifest, dict)
                and pairs.pair_is_usable(manifest_path.parent, cached_manifest)
            )
        output.append(row)
    output.sort(key=lambda row: (
        not row.get("available", False),
        row.get("footprint_status", "") != "exact_intersection",
        row.get("jwst_target_name", ""),
        row["euclid_tile_index"],
        row["jwst_observation_id"],
    ))
    position_keys = {
        _coverage_key(ra, dec)
        for row in output
        for ra, dec in [field_coordinates(row)]
        if ra is not None and dec is not None
    }
    status = {
        "source_files": sources,
        "partial": bool(manifest.get("partial", False)),
        "source_manifest": manifest,
        "count": len(output),
        "coverage_scan": _coverage_scan_summary(coverage_scan, len(position_keys), position_keys),
    }
    return output, status


def find_overlap_row(archive: str, tile_index: str, observation_id: str) -> dict[str, Any] | None:
    key = (archive.lower(), text_of(tile_index), text_of(observation_id))
    rows, _ = overlap_rows()
    return next(
        (row for row in rows if (
            row.get("jwst_archive"), row.get("euclid_tile_index"), row.get("jwst_observation_id"),
        ) == key),
        None,
    )


def _location_components(rows: list[dict[str, Any]], link_arcsec: float = 1.0) -> list[list[int]]:
    """Connected components of duplicate JWST position rows within one arcsec."""
    parents = list(range(len(rows)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(left: int, right: int) -> None:
        left_root, right_root = root(left), root(right)
        if left_root != right_root:
            parents[right_root] = left_root

    coordinates = [field_coordinates(row) for row in rows]
    for index, coordinate in enumerate(coordinates):
        coordinate_ra, coordinate_dec = coordinate
        if coordinate_ra is None or coordinate_dec is None:
            continue
        for other_index, other in enumerate(coordinates[:index]):
            other_ra, other_dec = other
            if other_ra is None or other_dec is None:
                continue
            if angular_separation_arcsec(coordinate_ra, coordinate_dec, other_ra, other_dec) <= link_arcsec:
                join(index, other_index)
    grouped: dict[int, list[int]] = {}
    for index in range(len(rows)):
        grouped.setdefault(root(index), []).append(index)
    return list(grouped.values())


def _location_products(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Choose one best calibrated JWST product for each filter at a location."""
    raw_rows = [dict(raw) for raw in rows]
    candidates: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in raw_rows:
        band = jwst_filter_name(row)
        if not band:
            continue  # detector-only archive rows duplicate a named filter product
        instrument = text_of(row.get("jwst_instrument") or "JWST imaging")
        candidates.setdefault((instrument, band), []).append(row)

    # Some archive rows name a detector but omit the filter entirely.  Keep a
    # location selectable rather than silently dropping it; the downloaded
    # FITS header then supplies the real filter name in the saved manifest.
    if not candidates and raw_rows:
        fallback = raw_rows[0]
        instrument = text_of(fallback.get("jwst_instrument") or "JWST imaging")
        candidates[(instrument, "JWST")] = raw_rows

    def rank(row: Mapping[str, Any]) -> tuple[int, int, str]:
        observation = text_of(row.get("jwst_observation_id")).lower()
        # ESA ``oNNN`` products are field mosaics; detector readouts are a
        # fallback only when a mosaic is not in the discovery table.
        return (
            0 if re.search(r"(?:^|[-_])o\d+", observation) else 1,
            -int(number_of(row.get("jwst_exposure_time_s")) or 0),
            observation,
        )

    selected = [min(options, key=rank) for options in candidates.values()]
    return sorted(selected, key=lambda row: (
        text_of(row.get("jwst_instrument")), jwst_filter_name(row),
        text_of(row.get("jwst_observation_id")),
    ))


def location_groups() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collapse archive products into selectable sky locations and JWST bands."""
    rows, status = overlap_rows()
    groups: list[dict[str, Any]] = []
    for component in _location_components(rows):
        source_rows = [rows[index] for index in component]
        products = _location_products(source_rows)
        if not products:
            continue
        representative = products[0]
        ra, dec = field_coordinates(representative)
        if ra is None or dec is None:
            continue
        identifier = location_id(ra, dec, 30.0)
        manifest_path = pairs.pair_root() / identifier / "manifest.json"
        available = False
        if manifest_path.exists():
            try:
                cached_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                cached_manifest = None
            available = isinstance(cached_manifest, dict) and pairs.pair_is_usable(
                manifest_path.parent, cached_manifest,
            )
        group = dict(representative)
        group.update({
            "field_id": identifier,
            "jwst_product_count": len(products),
            "jwst_row_count": len(source_rows),
            "jwst_filters": ", ".join(jwst_filter_name(product) for product in products),
            "jwst_products": products,
            "available": available,
        })
        groups.append(group)
    groups.sort(key=lambda row: (
        not row.get("available", False),
        row.get("jwst_target_name", ""), row["field_id"],
    ))
    grouped_status = dict(status)
    grouped_status["product_count"] = len(rows)
    grouped_status["count"] = len(groups)
    return groups, grouped_status


def find_location_group(identifier: str) -> dict[str, Any] | None:
    groups, _ = location_groups()
    return next((group for group in groups if group.get("field_id") == identifier), None)
