"""JWST imaging over the committed Euclid Q1 tiles, found with cone searches in MAST.

The overlap is tested here, between the ``s_region`` of an observation and the polygons of the tiles. The
results are merged into ``overlap.csv``, from which pairs are downloaded, and into the file of footprints that
the sky atlas draws.
"""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from euclid_polish.io.damaged import DamagedFileError
from euclid_polish.io.tolerant import read_json
from euclid_polish_lab.catalog import jwst_overlap
from euclid_polish_lab.catalog.jwst_overlap import overlap_root
from euclid_polish_lab.io.archive_values import number_of, row_value, text_of, write_json
from euclid_polish_lab.sky.observation import q1_mer_tiles
from euclid_polish_lab.sky.observation.q1_fields import angular_separation_deg

#: Candidate cone around each Euclid tile center and the largest field cone.
DISCOVERY_RADIUS_DEG = 0.55
DISCOVERY_MAX_CONE_DEG = 3.0
FOOTPRINTS_VERSION = 1
#: The columns of the overlap table that tell its rows apart.
_KEY_COLUMNS = ("jwst_archive", "euclid_tile_index", "jwst_observation_id")
_S_REGION_TOKEN = re.compile(r"[A-Za-z]+|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def footprints_path() -> Path:
    """Cached JWST MAST footprints (polygons) written by discovery."""
    return overlap_root() / "jwst_footprints.json"


def parse_s_region(value: Any) -> list[list[list[float]]]:
    """Every polygon of an STC-S ``s_region`` (``POLYGON [frame] ra dec …``,
    possibly several ``POLYGON`` clauses / ``UNION``); ``[]`` when none."""
    clauses: list[list[float]] = []
    current: list[float] | None = None
    for token in _S_REGION_TOKEN.findall(text_of(value)):
        if token.isalpha():
            if token.upper() == "POLYGON":
                if current is not None:
                    clauses.append(current)
                current = []
            continue                                # frame names, UNION …
        if current is not None:
            current.append(float(token))
    if current is not None:
        clauses.append(current)
    out: list[list[list[float]]] = []
    for flat in clauses:
        points = [[flat[i] % 360.0, flat[i + 1]] for i in range(0, len(flat) - 1, 2)]
        if len(points) > 3 and points[0] == points[-1]:
            points = points[:-1]
        if len(points) >= 3 and all(math.isfinite(v) and -90.0 <= p[1] <= 90.0
                                    for p in points for v in p):
            out.append(points)
    return out


def load_footprints() -> dict[str, Any]:
    """``{version, updated_utc, fields, footprints: {obs_id: {...}}}``."""
    payload = read_json(footprints_path())
    if payload is None or payload.get("version") != FOOTPRINTS_VERSION:
        return {"version": FOOTPRINTS_VERSION, "footprints": {}, "fields": [], "regions": []}
    payload.setdefault("footprints", {})
    return payload


def discovery_tiles(*, fields: Iterable[str] | None = None,
                    region: tuple[float, float, float] | None = None
                    ) -> list[q1_mer_tiles.Q1Tile]:
    """Q1 tiles a discovery covers: named fields / regions (``EDF-N``,
    ``LDN1641`` …), or a cone ``(ra, dec, radius_deg)``; every tile when both
    are empty."""
    tiles = list(q1_mer_tiles.load_tiles())
    names = {str(name).strip().upper() for name in (fields or []) if str(name).strip()}
    if names:
        tiles = [tile for tile in tiles if str(tile.region or "").upper() in names]
    if region is not None:
        ra, dec, radius = region
        tiles = [tile for tile in tiles
                 if angular_separation_deg(ra, dec, tile.ra, tile.dec) <= float(radius) + 0.4]
    return tiles


def _damaged(path: Path, reason: object) -> DamagedFileError:
    return DamagedFileError(f"{path} is damaged ({reason}), and an update would lose what it holds. Restore "
                            "it from a copy, or move it away to start a new one.")


def _read_overlap_csv(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    """The stored overlap table by :func:`_row_key`, empty when there is no file yet."""
    if not path.is_file():
        return {}
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames or ()
            rows = [dict(row) for row in reader]
    except (csv.Error, UnicodeDecodeError) as exc:
        raise _damaged(path, exc) from exc
    if not set(_KEY_COLUMNS) <= set(columns):
        raise _damaged(path, f"it has no columns {', '.join(_KEY_COLUMNS)}")
    return {key: row for row in rows if all(key := _row_key(row))}


def _read_footprints() -> dict[str, Any]:
    """The stored footprints to add to; a damaged file is refused."""
    path = footprints_path()
    if path.is_file() and read_json(path) is None:
        raise _damaged(path, "it holds no JSON object")
    return load_footprints()


@dataclass(frozen=True)
class _Match:
    """The Q1 tiles that one JWST observation covers and how that was decided."""

    tiles: list[q1_mer_tiles.Q1Tile]
    polygons: list[list[list[float]]]
    status: str
    method: str


def _match(jwst: Mapping[str, Any], tiles: Sequence[q1_mer_tiles.Q1Tile]) -> _Match:
    """Exact intersection with the footprint that MAST gives, else the tiles whose center is near."""
    polygons = parse_s_region(row_value(jwst, "s_region", "stc_s"))
    if polygons:
        outlines = [[(ra, dec) for ra, dec in polygon] for polygon in polygons]
        covered = [tile for tile in tiles
                   if any(q1_mer_tiles.polygons_intersect(outline, tile.polygon) for outline in outlines)]
        return _Match(covered, polygons, "exact_intersection", "q1_polygon_vs_jwst_s_region")
    distances = [jwst_overlap.distance_deg({"ra": tile.ra, "dec": tile.dec}, jwst) for tile in tiles]
    near = [tile for tile, distance in zip(tiles, distances, strict=True)
            if (distance or 1e9) <= DISCOVERY_RADIUS_DEG]
    return _Match(near, polygons, "candidate_only", "tile_center_radius")


def _footprint(obs_id: str, jwst: Mapping[str, Any], match: _Match) -> dict[str, Any]:
    """One observation as the footprints layer of the atlas reads it."""
    return {
        "obs_id": obs_id,
        "instrument": text_of(row_value(jwst, "instrument_name", "instrument")),
        "filters": text_of(row_value(jwst, "filters", "filter")),
        "target": text_of(row_value(jwst, "target_name", "targetname")),
        "proposal_id": text_of(row_value(jwst, "proposal_id")),
        "exptime_s": number_of(row_value(jwst, "t_exptime", "exposure_time")),
        "ra": number_of(row_value(jwst, "s_ra", "ra")),
        "dec": number_of(row_value(jwst, "s_dec", "dec")),
        "polygons": match.polygons,
        "status": match.status,
        "euclid_tiles": sorted({tile.tile for tile in match.tiles}),
        "fields": sorted({str(tile.region) for tile in match.tiles if tile.region}),
    }


def _row_key(row: Mapping[str, Any]) -> tuple[str, str, str]:
    archive, tile, observation = (text_of(row.get(column)) for column in _KEY_COLUMNS)
    return archive, tile, observation


def discover_jwst_overlap(
    *,
    fields: Iterable[str] | None = None,
    region: tuple[float, float, float] | None = None,
    refresh: bool = False,
    public_only: bool = True,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Find public JWST imaging overlapping Q1 and cache it for pairing.

    Works like :func:`euclid_polish_lab.catalog.jwst_overlap.discover`: the same MAST cone queries
    (``Observations.query_criteria``, cached under ``mast/scope_*.json``),
    direct-imaging/public filters and CSV row format — but the Euclid side is
    the committed Q1 MER polygons, so the exact test (MAST ``s_region`` ∩
    tile polygon) runs locally instead of one Euclid TAP query per JWST
    observation, and the scope can be limited to fields or a cone. Results
    MERGE into ``overlap.csv`` / ``overlap.json`` (the rows that pairing reads) and
    ``jwst_footprints.json`` (the atlas's footprints layer).
    """
    tiles = discovery_tiles(fields=fields, region=region)
    if not tiles:
        raise ValueError("no Q1 MER tile lies in the requested discovery scope")
    tile_rows = {tile.tile: {"tile_index": tile.tile, "ra": tile.ra, "dec": tile.dec, "file_name": ""}
                 for tile in tiles}
    by_id = {tile.tile: tile for tile in tiles}
    groups = jwst_overlap.split_euclid_groups(
        list(tile_rows.values()), DISCOVERY_RADIUS_DEG, DISCOVERY_MAX_CONE_DEG)
    cache_dir = overlap_root()
    cache_dir.mkdir(parents=True, exist_ok=True)
    stored = _read_overlap_csv(cache_dir / "overlap.csv")
    footprints = _read_footprints()
    known = footprints["footprints"]
    found: dict[tuple[str, str, str], dict[str, Any]] = {}
    candidates = exact_obs = 0
    for number, group in enumerate(groups):
        if progress:
            progress(number, len(groups), f"MAST cone {number + 1}/{len(groups)}")
        scope = jwst_overlap.scope_for_tiles(group, DISCOVERY_RADIUS_DEG)
        group_tiles = [by_id[str(row["tile_index"])] for row in group]
        for jwst in jwst_overlap.mast_rows_for_scope(scope, cache_dir=cache_dir, refresh=refresh):
            if not jwst_overlap.is_direct_imaging(jwst) or (
                    public_only and not jwst_overlap.is_public(jwst)):
                continue
            candidates += 1
            match = _match(jwst, group_tiles)
            if not match.tiles:
                continue
            exact_obs += bool(match.polygons)
            for tile in match.tiles:
                row = jwst_overlap.output_row(
                    tile_rows[tile.tile], jwst, backend="mast", status=match.status, method=match.method)
                found[_row_key(row)] = row
            obs_id = text_of(row_value(jwst, "obs_id", "observationid", "observation_id"))
            if obs_id:
                known[obs_id] = _footprint(obs_id, jwst, match)
    if progress:
        progress(len(groups), len(groups), "writing the overlap cache")
    rows = sorted({**stored, **found}.values(), key=_row_key)
    jwst_overlap.write_csv(cache_dir / "overlap.csv", rows)
    now = datetime.now(UTC).isoformat()
    scope_names = sorted({str(tile.region) for tile in tiles if tile.region})
    manifest = {
        "created_utc": now, "jwst_archive": "mast", "radius_deg": DISCOVERY_RADIUS_DEG,
        "public_only": bool(public_only), "euclid_tile_count": len(tiles),
        "euclid_query_scope_count": len(groups), "partial": False,
        "jwst_candidate_count": candidates,
        "exact_intersection_observation_count": exact_obs,
        "result_count": len(rows), "new_result_count": len(found),
        "fields": scope_names,
        "region": list(region) if region is not None else None,
        "euclid_footprints": "euclid_polish_lab/sky/observation/q1_mer_tiles.json",
        "exact_intersections_require_mast_s_region": True,
    }
    write_json(cache_dir / "overlap.json", {"manifest": manifest, "rows": rows})
    footprints["updated_utc"] = now
    footprints["fields"] = sorted(set(footprints.get("fields") or []) | set(scope_names))
    if region is not None:
        footprints.setdefault("regions", []).append(list(region))
    write_json(footprints_path(), footprints)
    return {**manifest, "footprint_count": len(known)}


def footprints_in_cone(ra: float, dec: float, radius_deg: float,
                       *, limit: int = 2000) -> dict[str, Any]:
    """Cached JWST footprints whose center (or any vertex) lies within
    ``radius_deg`` of ``(ra, dec)``."""
    payload = load_footprints()
    items = []
    for item in payload["footprints"].values():
        points = [(item.get("ra"), item.get("dec"))] + [
            (p[0], p[1]) for poly in item.get("polygons") or [] for p in poly]
        near = any(
            a is not None and b is not None
            and angular_separation_deg(ra, dec, float(a), float(b)) <= radius_deg
            for a, b in points)
        if near:
            items.append(item)
    items.sort(key=lambda item: angular_separation_deg(
        ra, dec, float(item.get("ra") or 0.0), float(item.get("dec") or 0.0)))
    return {
        "ready": footprints_path().is_file(),
        "updated_utc": payload.get("updated_utc"),
        "fields": payload.get("fields") or [],
        "count": len(items),
        "truncated": len(items) > limit,
        "footprints": items[:limit],
    }
