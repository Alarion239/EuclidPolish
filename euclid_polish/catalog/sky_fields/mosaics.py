"""The mosaics of one archive release that hold a whole cutout."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from astropy.table import Table

from euclid_polish.catalog.downloader import query_mosaic_tiles
from euclid_polish.catalog.sky_fields.sphere import unit_vector, unit_vectors
from euclid_polish.config import Config

__all__ = ["MOSAIC_PRODUCT_TYPE", "covering_mosaics", "fov_clearance_deg", "mosaic_query"]

MOSAIC_PRODUCT_TYPE = "DpdMerBksMosaic"
_COVERAGE_METHOD = "INTERSECTS TAP prefilter plus convex spherical FOV half-space containment"

# The archive writes the polygon of a field of view in one of these forms.
_FOV_FORMS = (
    re.compile(r"^\s*POLYGON\s*\(\s*['\"]?ICRS['\"]?\s*,\s*(.+?)\s*\)\s*$", re.IGNORECASE),
    re.compile(r"^\s*POLYGON(?:\s+ICRS)?\s+(.+?)\s*$", re.IGNORECASE),
    re.compile(r"^\s*\(\s*(.+?)\s*\)\s*$"),
)

QueryRunner = Callable[[str], tuple[Table | Iterable[Any] | None, str]]


def _cell(row: Any, name: str) -> Any:
    """One cell of an archive table, whatever the case of its column; None if it is missing or masked."""
    for candidate in (name, name.lower(), name.upper()):
        try:
            value = row[candidate]
        except (KeyError, IndexError, TypeError):
            continue
        if value is not None and not np.ma.is_masked(value):
            return np.asarray(value).item() if np.asarray(value).ndim == 0 else value
    return None


def _text(value: Any) -> str:
    if value is None or np.ma.is_masked(value):
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    return str(value).strip()


def _optional_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _fov_corners(fov: str) -> np.ndarray | None:
    """Unit vectors of the corners of a field of view, or None if the text is not a polygon."""
    match = next((found for form in _FOV_FORMS if (found := form.match(fov))), None)
    if match is None:
        return None
    try:
        numbers = [float(token) for token in match.group(1).replace(",", " ").split()]
    except ValueError:
        return None
    if len(numbers) < 6 or len(numbers) % 2:
        return None
    ra, dec = np.asarray(numbers[::2]), np.asarray(numbers[1::2])
    if not (np.all(np.isfinite(ra)) and np.all(np.isfinite(dec)) and np.all(np.abs(dec) <= 90.0)):
        return None
    corners = unit_vectors(ra, dec)
    # A closed polygon repeats its first corner.
    if len(corners) > 3 and float(corners[0] @ corners[-1]) > 1.0 - 1e-14:
        corners = corners[:-1]
    return corners


def fov_clearance_deg(fov: str, ra: float, dec: float) -> float | None:
    """Distance from a position to the edge of a convex field of view that contains it.

    Every edge of the polygon is a great circle, and the position must lie on the inner side of all of them.

    Parameters
    ----------
    fov : str
        The polygon, as ``POLYGON ICRS ra dec ...``, ``POLYGON('ICRS', ...)`` or ``(ra, dec, ...)``.
    ra, dec : float
        The position in degrees.

    Returns
    -------
    float or None
        The distance in degrees. None if the position is outside, or the text is not a convex polygon.
    """
    corners = _fov_corners(fov)
    if corners is None:
        return None
    normals = []
    for start, end in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        normal = np.cross(start, end)
        norm = float(np.linalg.norm(normal))
        if not math.isfinite(norm) or norm <= 1e-14:
            return None
        normals.append(normal / norm)
    position = unit_vector(ra, dec)
    signs = np.asarray([float(position @ normal) for normal in normals])
    tolerance = 1e-12
    if np.all(signs >= -tolerance):
        orientation = 1.0
    elif np.all(signs <= tolerance):
        orientation = -1.0
    else:
        return None
    # The half-spaces describe the polygon only if it is convex.
    if any(np.any(corners @ (orientation * normal) < -tolerance) for normal in normals):
        return None
    signed_sines = np.clip(orientation * signs, 0.0, 1.0)
    return math.degrees(float(np.min(np.arcsin(signed_sines))))


def mosaic_query(ra: float, dec: float, cutout_radius_deg: float, band_name: str, release: str) -> str:
    """ADQL for the mosaics of a band and release whose field of view touches a circle."""
    if not release:
        raise ValueError("the archive release must be non-empty")
    band = Config.get_band(band_name)
    escaped_release = release.replace("'", "''")
    where = [
        f"instrument_name = '{band.archive_instrument}'",
        "technique = 'IMAGE'",
        f"product_type = '{MOSAIC_PRODUCT_TYPE}'",
        f"release_name = '{escaped_release}'",
    ]
    if band.archive_filter:
        where.append(f"filter_name = '{band.archive_filter}'")
    return (
        "SELECT mosaic_product_oid, release_name, product_type, fov, "
        "file_path, file_name, tile_index, instrument_name, filter_name, "
        "technique, ra, dec FROM sedm.mosaic_product WHERE "
        + " AND ".join(where)
        + " AND INTERSECTS(mosaic_product.fov, CIRCLE('ICRS', "
        f"{float(ra):.10f}, {float(dec):.10f}, "
        f"{float(cutout_radius_deg):.10f})) = 1"
    )


def _mosaic(row: Any, band_name: str, release: str) -> dict[str, Any] | None:
    """The record of one table row, or None if it is not a mosaic of the band and release."""
    band = Config.get_band(band_name)
    text = {name: _text(_cell(row, name)) for name in (
        "mosaic_product_oid", "release_name", "product_type", "tile_index", "file_path", "file_name",
        "instrument_name", "filter_name", "technique", "fov")}
    complete = all(text[name] for name in ("mosaic_product_oid", "tile_index", "file_path", "file_name"))
    expected = {"release_name": release, "product_type": MOSAIC_PRODUCT_TYPE,
                "instrument_name": band.archive_instrument, "technique": "IMAGE"}
    if band.archive_filter:
        expected["filter_name"] = band.archive_filter
    if not complete or any(text[name] != value for name, value in expected.items()):
        return None
    # The product id names the mosaic itself: one mosaic can have several files, and several releases can
    # repeat a product.
    key = f"{band_name}:{text['release_name']}:{text['mosaic_product_oid']}"
    return {
        **text,
        "parent_id": hashlib.sha256(key.encode("utf-8")).hexdigest()[:20],
        "file_path": f"{text['file_path'].rstrip('/')}/{text['file_name']}",
        "mosaic_ra": _optional_float(_cell(row, "ra")),
        "mosaic_dec": _optional_float(_cell(row, "dec")),
        "coverage_method": _COVERAGE_METHOD,
    }


def covering_mosaics(
    ra: float, dec: float, cutout_radius_deg: float, band_name: str, *, release: str,
    query_runner: QueryRunner = query_mosaic_tiles,
) -> tuple[list[dict[str, Any]], str]:
    """The mosaics of a band that contain a whole circle around a position.

    The archive only says which mosaics touch the circle; the containment is checked here.

    Parameters
    ----------
    ra, dec : float
        Center in degrees.
    cutout_radius_deg : float
        Radius of the circle.
    band_name : str
        Band of the mosaics.
    release : str
        Exact ``release_name`` of the archive.
    query_runner : callable, optional
        ``query -> (rows or None, error)``.

    Returns
    -------
    mosaics : list of dict
        One record per mosaic, always in the same order.
    reason : str
        Why there is none; empty otherwise.
    """
    rows, error = query_runner(mosaic_query(ra, dec, cutout_radius_deg, band_name, release))
    if rows is None:
        return [], error or "archive parent query failed"
    mosaics = []
    crossed_edge = False
    for row in rows:
        mosaic = _mosaic(row, band_name, release)
        if mosaic is None:
            continue
        clearance = fov_clearance_deg(mosaic["fov"], ra, dec)
        if clearance is None or clearance < float(cutout_radius_deg):
            crossed_edge = True
            continue
        mosaics.append({**mosaic, "coverage_clearance_deg": clearance})
    mosaics.sort(key=lambda item: (
        item["release_name"], item["mosaic_product_oid"], item["tile_index"], item["file_path"]))
    if mosaics:
        return mosaics, ""
    if crossed_edge:
        return [], "intersecting parents did not fully contain the requested cutout"
    # Manifests of VIS samples count their rejections under this text without the band.
    band_text = "" if band_name == "VIS" else f"{band_name} "
    return [], f"no {release} {band_text}{MOSAIC_PRODUCT_TYPE} parent intersected the request"
