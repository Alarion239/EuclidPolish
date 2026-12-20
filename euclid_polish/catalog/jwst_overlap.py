"""Public JWST imaging that overlaps the Euclid mosaics.

Euclid's VIS mosaic centers come from the public ``sedm.mosaic_product`` table and
nearby JWST observations from cone searches in MAST or the ESA JWST archive. A JWST
``s_region`` polygon is then intersected with ``mosaic_product.fov`` on the Euclid
archive, which gives the exact overlap. Every response is cached, so a repeated run
does not repeat completed queries. No FITS image is downloaded.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astroquery.esa.euclid import Euclid
from astroquery.esa.jwst import Jwst
from astroquery.mast import Observations

from euclid_polish.config import Config
from euclid_polish.io import atomic
from euclid_polish.io.tolerant import finite

_LOGGER = logging.getLogger(__name__)

_DIRECT_INSTRUMENTS = {"NIRCAM", "MIRI", "NIRISS"}
_S_REGION_RE = re.compile(r"^\s*POLYGON(?:\s+ICRS)?\s+(.+?)\s*$", re.IGNORECASE)
_CSV_FIELDS = [
    "euclid_tile_index",
    "euclid_ra_deg",
    "euclid_dec_deg",
    "euclid_file_name",
    "jwst_archive",
    "jwst_observation_id",
    "jwst_obsid",
    "jwst_target_name",
    "jwst_proposal_id",
    "jwst_instrument",
    "jwst_filters",
    "jwst_data_rights",
    "jwst_exposure_time_s",
    "jwst_ra_deg",
    "jwst_dec_deg",
    "jwst_distance_deg",
    "jwst_data_url",
    "jwst_jpeg_url",
    "jwst_s_region",
    "footprint_status",
    "overlap_method",
]


def overlap_root() -> Path:
    """Folder of the JWST products that overlap Euclid, with their archive caches."""
    return Path(Config.DATA_DIR) / "jwst_euclid_overlap"


def _text(value: Any) -> str:
    """Convert archive scalar values to stable JSON/CSV text."""
    if value is None:
        return ""
    try:
        if np.ma.is_masked(value):
            return ""
        value = value.item() if hasattr(value, "item") else value
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text in {"--", "nan", "None", "null"} else text


def _float(value: Any) -> float | None:
    return finite(_text(value))


def _row_value(row: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in row:
            return row[name]
    return None


def is_direct_imaging(row: Mapping[str, Any]) -> bool:
    """Keep direct NIRCam/MIRI/NIRISS imaging, excluding spectroscopy/WFSS."""
    instrument = _text(_row_value(row, "instrument_name", "instrument")).upper()
    exp_type = _text(_row_value(row, "exp_type", "exposure_type")).upper()
    if instrument.split("/")[0] not in _DIRECT_INSTRUMENTS:
        return False
    if "/IMAGE" in instrument or instrument.endswith("IMAGE"):
        return True
    if "IMAGE" in exp_type:
        return not any(token in exp_type for token in ("GRISM", "WFSS", "SOSS", "IFU", "SLIT"))
    return False


def is_public(row: Mapping[str, Any]) -> bool:
    """Whether an archive row is public; a row that states no rights counts as public."""
    rights = _text(_row_value(row, "dataRights", "data_rights", "public", "data_rights_status")).upper()
    return not rights or rights in {"PUBLIC", "TRUE", "T", "1", "YES"}


def _jsonable(value: Any) -> Any:
    """Make Astropy/numpy archive values serialisable without losing metadata."""
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    try:
        if np.ma.is_masked(value):
            return None
        if isinstance(value, np.ndarray):
            return value.tolist()
        if hasattr(value, "item"):
            return _jsonable(value.item())
    except (TypeError, ValueError):
        pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return _text(value)


def write_json(path: Path, payload: Any) -> None:
    """Write archive values as readable JSON, atomically."""
    atomic.write_json(path, _jsonable(payload), indent=2, sort_keys=True)


def read_cache(path: Path, *, refresh: bool) -> Any | None:
    """A cached response, or ``None`` when it is absent, unreadable or ``refresh`` is set."""
    if refresh or not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def cache_key(value: str) -> str:
    """Short file-name-safe digest of a query description."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def table_rows(table: Any) -> list[dict[str, Any]]:
    """Convert the Astropy table of an archive response to ordinary dictionaries."""
    if table is None:
        raise ValueError("The archive returned no table")
    names = list(getattr(table, "colnames", []))
    return [{name: _jsonable(row[name]) for name in names} for row in table]


def _load_euclid_tiles(cache_dir: Path, *, refresh: bool) -> list[dict[str, Any]]:
    cache_path = cache_dir / "euclid_vis_mosaics.json"
    cached = read_cache(cache_path, refresh=refresh)
    if cached is not None:
        return list(cached["rows"])

    query = (
        "SELECT file_path, file_name, tile_index, instrument_name, filter_name, ra, dec "
        "FROM sedm.mosaic_product "
        "WHERE instrument_name = 'VIS' AND technique = 'IMAGE'"
    )
    Euclid.ROW_LIMIT = -1
    job = Euclid.launch_job_async(query)
    if job is None:
        raise RuntimeError("Euclid archive returned no job for the VIS mosaic query")
    rows = table_rows(job.get_results())

    # Multiple product versions can describe one tile.  Keep one stable row;
    # the exact archive-side intersection below queries all matching products.
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        tile = _text(row.get("tile_index"))
        ra = _float(row.get("ra"))
        dec = _float(row.get("dec"))
        if tile and ra is not None and dec is not None:
            unique.setdefault(tile, row)
    output = list(unique.values())
    write_json(cache_path, {"query": query, "rows": output})
    return output


def _angular_distance_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    dra = math.radians((ra1 - ra2 + 180) % 360 - 180)
    dec1_rad = math.radians(dec1)
    dec2_rad = math.radians(dec2)
    cos_angle = (
        math.sin(dec1_rad) * math.sin(dec2_rad)
        + math.cos(dec1_rad) * math.cos(dec2_rad) * math.cos(dra)
    )
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_angle))))


def _euclid_tile_groups(tiles: list[dict[str, Any]], link_deg: float = 3.0) -> list[list[dict[str, Any]]]:
    """Group neighboring Euclid tiles so archive cones are not repeated per tile."""
    points = [(_float(tile.get("ra")), _float(tile.get("dec"))) for tile in tiles]
    groups: list[list[dict[str, Any]]] = []
    unseen = set(range(len(tiles)))
    while unseen:
        first = unseen.pop()
        pending = [first]
        indices = [first]
        while pending:
            current = pending.pop()
            ra1, dec1 = points[current]
            if ra1 is None or dec1 is None:
                continue
            linked = []
            for other in unseen:
                ra2, dec2 = points[other]
                if (
                    ra2 is not None
                    and dec2 is not None
                    and _angular_distance_deg(ra1, dec1, ra2, dec2) <= link_deg
                ):
                    linked.append(other)
            for other in linked:
                unseen.remove(other)
                pending.append(other)
                indices.append(other)
        groups.append([tiles[index] for index in indices])
    return sorted(groups, key=lambda group: _text(group[0].get("tile_index")))


def scope_for_tiles(tiles: list[dict[str, Any]], radius_deg: float) -> dict[str, Any]:
    """Return a spherical-cap query covering a connected Euclid tile group."""
    vectors = []
    for tile in tiles:
        ra = math.radians(float(tile["ra"]))
        dec = math.radians(float(tile["dec"]))
        vectors.append((math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)))
    mean = np.asarray(vectors, dtype=float).mean(axis=0)
    center_ra = math.degrees(math.atan2(mean[1], mean[0])) % 360.0
    center_dec = math.degrees(math.atan2(mean[2], math.hypot(mean[0], mean[1])))
    extent = max(
        _angular_distance_deg(center_ra, center_dec, float(tile["ra"]), float(tile["dec"]))
        for tile in tiles
    )
    tile_ids = ",".join(sorted(_text(tile["tile_index"]) for tile in tiles))
    return {
        "center_ra": center_ra,
        "center_dec": center_dec,
        "query_radius_deg": extent + radius_deg,
        "tile_ids": tile_ids,
    }


def split_euclid_groups(
    tiles: list[dict[str, Any]], radius_deg: float, max_cone_deg: float,
) -> list[list[dict[str, Any]]]:
    """Split connected fields until each archive cone is bounded."""
    pending = list(_euclid_tile_groups(tiles))
    output: list[list[dict[str, Any]]] = []
    while pending:
        group = pending.pop()
        scope = scope_for_tiles(group, radius_deg)
        if scope["query_radius_deg"] <= max_cone_deg or len(group) <= 1:
            output.append(group)
            continue
        ra_values = [float(tile["ra"]) for tile in group]
        dec_values = [float(tile["dec"]) for tile in group]
        ra_span = (max(ra_values) - min(ra_values)) * math.cos(math.radians(float(scope["center_dec"])))
        dec_span = max(dec_values) - min(dec_values)
        if dec_span >= ra_span:
            ordered = sorted(group, key=lambda tile: float(tile["dec"]))
        else:
            ordered = sorted(group, key=lambda tile: float(tile["ra"]))
        midpoint = len(ordered) // 2
        pending.append(ordered[:midpoint])
        pending.append(ordered[midpoint:])
    return sorted(output, key=lambda group: _text(group[0].get("tile_index")))


def _scope_file(scope: Mapping[str, Any]) -> str:
    return f"scope_{cache_key(f"{scope['tile_ids']}:{scope['query_radius_deg']:.6f}")}.json"


def mast_rows_for_scope(
    scope: Mapping[str, Any],
    *,
    cache_dir: Path,
    refresh: bool,
) -> list[dict[str, Any]]:
    """JWST science images that MAST lists in the cone of a :func:`scope_for_tiles` scope."""
    cache_path = cache_dir / "mast" / _scope_file(scope)
    cached = read_cache(cache_path, refresh=refresh)
    if cached is not None:
        return list(cached["rows"])

    coord = SkyCoord(ra=float(scope["center_ra"]), dec=float(scope["center_dec"]), unit="deg", frame="icrs")
    table = Observations.query_criteria(  # pyright: ignore[reportAttributeAccessIssue] - made at run time
        coordinates=coord,
        radius=float(scope["query_radius_deg"]) * u.deg,
        obs_collection="JWST",
        intentType="science",
        dataproduct_type="image",
    )
    rows = table_rows(table)
    write_json(cache_path, {**scope, "rows": rows})
    return rows


def _esa_rows_for_scope(
    scope: Mapping[str, Any],
    *,
    cache_dir: Path,
    refresh: bool,
) -> list[dict[str, Any]]:
    cache_path = cache_dir / "esa" / _scope_file(scope)
    cached = read_cache(cache_path, refresh=refresh)
    if cached is not None:
        return list(cached["rows"])

    coord = SkyCoord(ra=float(scope["center_ra"]), dec=float(scope["center_dec"]), unit="deg", frame="icrs")
    job = Jwst.cone_search(
        coordinate=coord, radius=float(scope["query_radius_deg"]) * u.deg, async_job=True,
    )
    table = job.get_results() if hasattr(job, "get_results") else job
    rows = table_rows(table)
    write_json(cache_path, {**scope, "rows": rows})
    return rows


def polygon_from_s_region(value: Any) -> list[tuple[float, float]] | None:
    """Corners ``(ra, dec)`` in degrees of an ``s_region`` polygon, or ``None`` for another shape."""
    text = _text(value)
    match = _S_REGION_RE.match(text)
    if match is None:
        return None
    tokens = match.group(1).replace(",", " ").split()
    try:
        numbers = [float(token) for token in tokens]
    except ValueError:
        return None
    if len(numbers) < 6 or len(numbers) % 2:
        return None
    points = list(zip(numbers[::2], numbers[1::2], strict=True))
    if any(not math.isfinite(ra) or not math.isfinite(dec) or not -90 <= dec <= 90 for ra, dec in points):
        return None
    return points


def _euclid_exact_matches(
    jwst: Mapping[str, Any],
    *,
    cache_dir: Path,
    refresh: bool,
) -> list[dict[str, Any]] | None:
    """Ask Euclid whether its VIS ``fov`` intersects a JWST ``s_region``."""
    polygon = polygon_from_s_region(_row_value(jwst, "s_region", "stc_s", "position_bounds_spoly"))
    if polygon is None:
        return None

    observation_id = _text(_row_value(jwst, "obs_id", "obsid", "observationid", "observation_id"))
    key = observation_id or repr(polygon)
    cache_path = cache_dir / "exact" / f"{cache_key(key)}.json"
    cached = read_cache(cache_path, refresh=refresh)
    if cached is not None:
        if cached.get("error"):
            return None
        return list(cached["rows"])

    values = ", ".join(f"{ra:.10f}, {dec:.10f}" for ra, dec in polygon)
    query = (
        "SELECT file_path, file_name, tile_index, instrument_name, filter_name, ra, dec "
        "FROM sedm.mosaic_product "
        "WHERE instrument_name = 'VIS' AND technique = 'IMAGE' "
        f"AND INTERSECTS(mosaic_product.fov, POLYGON('ICRS', {values})) = 1"
    )
    try:
        Euclid.ROW_LIMIT = -1
        job = Euclid.launch_job_async(query)
        if job is None:
            return None
        rows = table_rows(job.get_results())
    except Exception as exc:  # noqa: BLE001 — preserve candidate fallback on archive geometry errors
        write_json(cache_path, {"query": query, "error": f"{type(exc).__name__}: {exc}", "rows": []})
        return None
    write_json(cache_path, {"query": query, "rows": rows})
    return rows


def _jwst_identity(row: Mapping[str, Any], backend: str) -> str:
    observation_id = _text(_row_value(row, "obs_id", "obsid", "observationid", "observation_id"))
    archive_id = _text(_row_value(row, "ArchiveFileID", "archivefileid"))
    return f"{backend}:{observation_id or archive_id or repr(sorted(row.items()))}"


def distance_deg(tile: Mapping[str, Any], jwst: Mapping[str, Any]) -> float | None:
    """Separation in degrees of a tile center and a JWST pointing, ``None`` when either is unknown."""
    ra = _float(_row_value(jwst, "s_ra", "ra", "ra_deg", "target_ra"))
    dec = _float(_row_value(jwst, "s_dec", "dec", "dec_deg", "target_dec"))
    tile_ra = _float(tile.get("ra"))
    tile_dec = _float(tile.get("dec"))
    if ra is None or dec is None or tile_ra is None or tile_dec is None:
        return None
    return _angular_distance_deg(ra, dec, tile_ra, tile_dec)


def output_row(
    tile: Mapping[str, Any],
    jwst: Mapping[str, Any],
    *,
    backend: str,
    status: str,
    method: str,
) -> dict[str, Any]:
    """One row of the overlap table: a Euclid tile and a JWST observation that meets it."""
    return {
        "euclid_tile_index": _text(tile.get("tile_index")),
        "euclid_ra_deg": _float(tile.get("ra")),
        "euclid_dec_deg": _float(tile.get("dec")),
        "euclid_file_name": _text(tile.get("file_name")),
        "jwst_archive": backend,
        "jwst_observation_id": _text(_row_value(jwst, "obs_id", "observationid", "observation_id")),
        "jwst_obsid": _text(_row_value(jwst, "obsid", "objID", "archivefileid")),
        "jwst_target_name": _text(_row_value(jwst, "target_name", "targetname", "sci_targname")),
        "jwst_proposal_id": _text(_row_value(jwst, "proposal_id", "sci_pep_id")),
        "jwst_instrument": _text(_row_value(jwst, "instrument_name", "instrument")),
        "jwst_filters": _text(_row_value(jwst, "filters", "filter", "filter_name")),
        "jwst_data_rights": _text(_row_value(jwst, "dataRights", "data_rights", "public")),
        "jwst_exposure_time_s": _float(_row_value(jwst, "t_exptime", "exposure_time")),
        "jwst_ra_deg": _float(_row_value(jwst, "s_ra", "ra", "ra_deg", "target_ra")),
        "jwst_dec_deg": _float(_row_value(jwst, "s_dec", "dec", "dec_deg", "target_dec")),
        "jwst_distance_deg": distance_deg(tile, jwst),
        "jwst_data_url": _text(_row_value(jwst, "dataURL", "data_url", "access_url")),
        "jwst_jpeg_url": _text(_row_value(jwst, "jpegURL", "jpeg_url")),
        "jwst_s_region": _text(_row_value(jwst, "s_region", "stc_s", "position_bounds_spoly")),
        "footprint_status": status,
        "overlap_method": method,
    }


@dataclass
class _Overlaps:
    """What the search found so far. A row is kept once per archive, observation and tile."""

    rows: dict[tuple[str, str, str], dict[str, Any]] = field(default_factory=dict)
    candidates: set[tuple[str, str]] = field(default_factory=set)
    exact: set[tuple[str, str]] = field(default_factory=set)

    def add(self, tile: Mapping[str, Any], jwst: Mapping[str, Any], *, backend: str, status: str,
            method: str) -> None:
        key = (backend, _jwst_identity(jwst, backend), _text(tile.get("tile_index")))
        self.rows[key] = output_row(tile, jwst, backend=backend, status=status, method=method)

    def sorted_rows(self) -> list[dict[str, Any]]:
        return sorted(self.rows.values(), key=lambda row: (
            row["jwst_archive"], row["euclid_tile_index"], row["jwst_observation_id"]))


def _add_observation(found: _Overlaps, jwst: Mapping[str, Any], group: list[dict[str, Any]], *, backend: str,
                     radius_deg: float, cache_dir: Path, refresh: bool) -> None:
    """Add the tiles that one JWST observation covers, or those near it if it has no usable polygon."""
    identity = (backend, _jwst_identity(jwst, backend))
    found.candidates.add(identity)
    exact = _euclid_exact_matches(jwst, cache_dir=cache_dir, refresh=refresh) if backend == "mast" else None
    if exact is not None:
        found.exact.add(identity)
        for tile in exact:
            found.add(tile, jwst, backend=backend, status="exact_intersection",
                      method="euclid_fov_vs_jwst_s_region")
        return
    for tile in group:
        distance = distance_deg(tile, jwst)
        if distance is not None and distance <= radius_deg:
            found.add(tile, jwst, backend=backend, status="candidate_only", method="tile_center_radius")


def discover(
    *,
    cache_dir: Path,
    radius_deg: float,
    jwst_archive: str,
    refresh: bool,
    public_only: bool,
    max_cone_deg: float,
    scope_start: int = 0,
    scope_limit: int | None = None,
    log: Callable[[str], None] = _LOGGER.info,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Find the JWST images that overlap Euclid's VIS mosaics.

    Parameters
    ----------
    cache_dir : Path
        Folder of the cached archive responses.
    radius_deg : float, degrees
        Cone around each tile center in which JWST observations are considered.
    jwst_archive : {"mast", "esa", "both"}
        Archives to query. Only MAST rows carry a polygon for the exact overlap.
    refresh : bool
        Ignore cached responses.
    public_only : bool
        Drop observations that are still proprietary.
    max_cone_deg : float, degrees
        Larger fields are split until each archive cone is at most this wide.
    scope_start, scope_limit : int
        Process ``scope_limit`` query cones from this one on (all by default).
    log : callable
        Receives one line per cone.

    Returns
    -------
    rows : list of dict
        One row per (archive, tile, observation), see :func:`output_row`.
    manifest : dict
        The settings and counts of the run.
    """
    tiles = _load_euclid_tiles(cache_dir, refresh=refresh)
    groups = split_euclid_groups(tiles, radius_deg, max_cone_deg)
    backends = ["mast", "esa"] if jwst_archive == "both" else [jwst_archive]
    found = _Overlaps()

    scope_end = len(groups) if scope_limit is None else min(len(groups), scope_start + scope_limit)
    selected_groups = groups[scope_start:scope_end]
    for index, group in enumerate(selected_groups, start=scope_start + 1):
        scope = scope_for_tiles(group, radius_deg)
        log(
            f"[{index}/{len(groups)}] Euclid field with {len(group)} tiles "
            f"at {scope['center_ra']:.3f}, {scope['center_dec']:.3f} "
            f"(cone {scope['query_radius_deg']:.2f} deg)"
        )
        for backend in backends:
            finder = mast_rows_for_scope if backend == "mast" else _esa_rows_for_scope
            for jwst in finder(scope, cache_dir=cache_dir, refresh=refresh):
                if is_direct_imaging(jwst) and (is_public(jwst) or not public_only):
                    _add_observation(found, jwst, group, backend=backend, radius_deg=radius_deg,
                                     cache_dir=cache_dir, refresh=refresh)

    rows = found.sorted_rows()
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "jwst_archive": jwst_archive,
        "radius_deg": radius_deg,
        "public_only": public_only,
        "euclid_tile_count": len(tiles),
        "euclid_field_group_count": len(_euclid_tile_groups(tiles)),
        "euclid_query_scope_count": len(groups),
        "processed_scope_start": scope_start,
        "processed_scope_count": len(selected_groups),
        "partial": scope_start != 0 or scope_end != len(groups),
        "jwst_candidate_count": len(found.candidates),
        "exact_intersection_observation_count": len(found.exact),
        "result_count": len(rows),
        "exact_intersections_require_mast_s_region": True,
    }
    return rows, manifest


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write :func:`output_row` rows in the fixed column order of the overlap table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
