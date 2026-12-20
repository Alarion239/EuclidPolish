"""Cutouts of the Euclid Q1 MER mosaics from the tile that contains the position.

The tile is chosen from the committed Q1 polygons. Its mosaic comes from the ESA archive, or from the copy at
IRSA while the ESA archive is down. Positions outside every Q1 tile are looked up in the ESA archive.
"""

from __future__ import annotations

import contextlib
import csv
import gzip
import json
import os
import re
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlencode
from urllib.request import urlopen

import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.esa.euclid import Euclid

from euclid_polish.catalog import downloaded_fits
from euclid_polish.catalog.downloader import DownloadConfig, query_mosaic_tiles
from euclid_polish.catalog.jwst_overlap import overlap_root
from euclid_polish.io import atomic
from euclid_polish.io.archive_values import jsonable, table_rows, text_of
from euclid_polish.sky.observation import q1_mer_tiles

#: ``(tile, instrument, filter)`` → the resolved ``sedm.mosaic_product`` row.
_MOSAIC_PRODUCTS: dict[tuple[str, str, str], dict[str, Any]] = {}
_MOSAIC_LOCK = threading.Lock()
_PREFERRED_PRODUCT_TYPE = "DpdMerBksMosaic"
_PREFERRED_RELEASE = "Q1_R1"
#: Archives :func:`fetch_q1_cutout` tries, in order. A batch job can drop
#: ``"esa"`` while the ESA archive is down: each failed ESA attempt costs ~10 s
#: before the IRSA fallback.
Q1_CUTOUT_SOURCES: tuple[str, ...] = ("esa", "irsa")
_IRSA_TAP_SYNC = "https://irsa.ipac.caltech.edu/TAP/sync"
#: band name → (obscore obs_id suffix, energy_bandpassname)
_IRSA_BANDS: dict[str, tuple[str, str]] = {
    "VIS": ("VIS", "VIS"), "Y_E": ("NISP", "Y"), "J_E": ("NISP", "J"), "H_E": ("NISP", "H"),
}
_IRSA_URLS: dict[tuple[str, str], str] = {}
_IRSA_MOSAIC_URL = re.compile(r"https://[^\s<>\"']*/EUC_MER_BGSUB-MOSAIC-[^\s<>\"'/]*\.fits")
_IRSA_TIMEOUT_S = 120
_IRSA_CLOUD_HOST = "https://irsacloud.ipac.caltech.edu/"
_IRSA_IBE_HOST = "https://irsa.ipac.caltech.edu/"


def choose_q1_tile(ra: float, dec: float, size_arcsec: float) -> q1_mer_tiles.Q1Tile | None:
    """The committed Q1 MER tile a cutout at ``(ra, dec)`` must come from.

    The tile whose polygon contains the point, deepest inside it — preferring
    one whose margin also holds the whole ``size_arcsec`` box — never the
    nearest tile centre (which produced empty/partial cutouts at tile edges).
    ``None`` outside every Q1 footprint.
    """
    tile = q1_mer_tiles.best_tile(ra, dec, half_size_deg=float(size_arcsec) / 7200.0)
    if tile is not None:
        return tile
    containing = q1_mer_tiles.tiles_containing(ra, dec)
    return containing[0] if containing else None


def _mosaic_product(
    tile_id: str, instrument: str, filter_name: str | None,
) -> tuple[dict[str, Any] | None, str]:
    """The archive mosaic of one band of one MER tile (cached per process)."""
    key = (str(tile_id), str(instrument), str(filter_name or ""))
    with _MOSAIC_LOCK:
        cached = _MOSAIC_PRODUCTS.get(key)
    if cached is not None:
        return cached, ""
    if not str(tile_id).isdigit():
        return None, f"bad Q1 tile id {tile_id!r}"
    where = [f"instrument_name = '{instrument}'", f"tile_index = {int(tile_id)}"]
    if filter_name:
        where.append(f"filter_name = '{filter_name}'")
    query = (
        "SELECT file_path, file_name, tile_index, release_name, product_type, technique "
        "FROM sedm.mosaic_product WHERE " + " AND ".join(where)
    )
    rows, error = query_mosaic_tiles(query)
    if rows is None:
        return None, f"mosaic lookup failed: {error}"
    usable = [row for row in table_rows(cast(Iterable[Any], rows))
              if text_of(row.get("file_path")) and text_of(row.get("file_name"))]
    if not usable:
        return None, f"no {filter_name or instrument} mosaic product for Q1 tile {tile_id}"

    def rank(row: Mapping[str, Any]) -> tuple[bool, bool, bool, str]:
        return (
            text_of(row.get("product_type")) not in ("", _PREFERRED_PRODUCT_TYPE),
            text_of(row.get("technique")).upper() not in ("", "IMAGE"),
            text_of(row.get("release_name")) not in ("", _PREFERRED_RELEASE),
            text_of(row.get("file_name")),
        )

    best = dict(min(usable, key=rank))
    with _MOSAIC_LOCK:
        _MOSAIC_PRODUCTS[key] = best
    return best, ""


def _euclid_get_cutout(**kwargs: Any) -> Any:
    """``Euclid.get_cutout`` (a seam so tests never reach the archive)."""
    return Euclid.get_cutout(**kwargs)


def cached_mosaic_product(tile_id: str, band_name: str) -> dict[str, Any] | None:
    """The band product row :func:`fetch_q1_cutout` resolved for a tile, from
    the per-process cache only (never a query)."""
    config = DownloadConfig.for_band(band_name)
    with _MOSAIC_LOCK:
        return _MOSAIC_PRODUCTS.get((str(tile_id), str(config.instrument),
                                     str(config.filter_name or "")))


def fetch_q1_cutout(
    *,
    ra: float,
    dec: float,
    band_name: str,
    output_file: str,
    cutout_size_vis_pixels: int,
    tile: q1_mer_tiles.Q1Tile | None = None,
) -> tuple[bool, str | None]:
    """Fetch one band's cutout at ``(ra, dec)`` from the containing Q1 tile.

    Same contract as ``catalog.downloader.fetch_cutout_at`` (``(ok, error)``;
    every band covers ``cutout_size_vis_pixels × 0.1″``), but the MER tile is
    chosen from the committed Q1 polygons (:func:`choose_q1_tile`, or the
    given ``tile`` — one of :func:`q1_mer_tiles.tiles_containing`) and its
    band product is resolved by ``tile_index`` — one small TAP query per
    (tile, band), cached — instead of the nearest tile centre within 0.5°.
    """
    config = DownloadConfig.for_band(band_name, cutout_size_vis_pixels=cutout_size_vis_pixels)
    ok, error = config.validate()
    if not ok:
        return False, error
    side_arcsec = float(config.cutout_size) * float(config.pixel_scale_arcsec)
    if tile is None:
        tile = choose_q1_tile(ra, dec, side_arcsec)
    if tile is None:
        return False, f"({ra:.5f}, {dec:+.5f}) is outside the Q1 MER tile footprints"
    errors: list[str] = []
    for source in Q1_CUTOUT_SOURCES:
        if source == "esa":
            ok, error = _esa_q1_cutout(config, tile, ra, dec, side_arcsec, output_file)
        elif source == "irsa":
            ok, error = _irsa_q1_cutout(tile.tile, band_name, ra, dec, side_arcsec, output_file)
        else:
            raise ValueError(f"unknown Q1 cutout source {source!r}")
        if ok:
            return True, None
        errors.append(f"{source.upper()}: {error}")
    return False, "; ".join(errors) or "no Q1 cutout source configured"


def _esa_q1_cutout(config: DownloadConfig, tile: q1_mer_tiles.Q1Tile, ra: float, dec: float,
                   side_arcsec: float, output_file: str) -> tuple[bool, str | None]:
    """One band's cutout from the ESA Euclid archive (``Euclid.get_cutout``)."""
    product, error = _mosaic_product(tile.tile, config.instrument, config.filter_name)
    if product is None:
        return False, error
    try:
        _euclid_get_cutout(
            file_path=euclid_product_path(product),
            instrument=config.instrument,
            id=int(tile.tile),
            coordinate=SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs"),
            radius=(side_arcsec / 2.0) * u.arcsec,
            output_file=str(output_file),
        )
    except Exception as exc:  # noqa: BLE001 - archive errors become the (ok, error) contract
        return False, f"get_cutout failed: {type(exc).__name__}: {exc}"
    if not (os.path.exists(output_file) and os.path.getsize(output_file) > 0):
        return False, "downloaded file is empty"
    return True, None


def _irsa_text(url: str, params: Mapping[str, str] | None = None) -> str:
    """GET (or form-POST ``params`` to) an IRSA endpoint; the response text.
    A seam so tests never reach IRSA."""
    data = urlencode(dict(params)).encode() if params is not None else None
    with urlopen(url, data=data, timeout=_IRSA_TIMEOUT_S) as response:
        return response.read().decode("utf-8", "replace")


def _irsa_download(url: str, output_file: str) -> None:
    """Stream an IRSA file (an IBE cutout URL) to ``output_file`` atomically.

    IBE serves some cutouts gzip-compressed (``application/gzip``, e.g. the
    LDN1641 tiles); those are decompressed so the file is plain FITS.
    """
    with atomic.temporary_sibling(Path(output_file), ".fits") as temporary:
        with urlopen(url, timeout=_IRSA_TIMEOUT_S) as response:
            payload = response.read()
        if payload[:2] == b"\x1f\x8b":
            payload = gzip.decompress(payload)
        temporary.write_bytes(payload)
        os.replace(temporary, output_file)


def _irsa_mosaic_url(tile_id: str, band_name: str) -> tuple[str | None, str]:
    """The IRSA URL of one band's background-subtracted MER mosaic (cached)."""
    if not str(tile_id).isdigit():
        return None, f"bad Q1 tile id {tile_id!r}"
    if band_name not in _IRSA_BANDS:
        return None, f"no IRSA mapping for band {band_name!r}"
    key = (str(tile_id), band_name)
    with _MOSAIC_LOCK:
        cached = _IRSA_URLS.get(key)
    if cached:
        return cached, ""
    suffix, bandpass = _IRSA_BANDS[band_name]
    query = ("SELECT obs_id, energy_bandpassname, access_url FROM ivoa.obscore "
             "WHERE obs_collection = 'euclid_DpdMerBksMosaic' "
             f"AND obs_id = '{int(tile_id)}_{suffix}' AND energy_bandpassname = '{bandpass}'")
    try:
        rows = list(csv.DictReader(_irsa_text(
            _IRSA_TAP_SYNC, {"QUERY": query, "LANG": "ADQL", "FORMAT": "csv"}).splitlines()))
        links = [row["access_url"] for row in rows if (row.get("access_url") or "").strip()]
        if not links:
            return None, f"IRSA has no {bandpass} mosaic for Q1 tile {tile_id}"
        urls = _IRSA_MOSAIC_URL.findall(_irsa_text(links[0].strip()))
    except Exception as exc:  # noqa: BLE001 - archive errors become the (ok, error) contract
        return None, f"IRSA lookup failed: {type(exc).__name__}: {exc}"
    if not urls:
        return None, f"IRSA datalink lists no BGSUB mosaic for {tile_id} {bandpass}"
    # Since 2026-11 the datalink points at IRSA's cloud copy, which serves whole files only
    # (a cutout query there is HTTP 400); IBE on the main host serves the same path with cutouts.
    url = urls[0].replace(_IRSA_CLOUD_HOST, _IRSA_IBE_HOST, 1)
    with _MOSAIC_LOCK:
        _IRSA_URLS[key] = url
    return url, ""


def _irsa_q1_cutout(tile_id: str, band_name: str, ra: float, dec: float,
                    side_arcsec: float, output_file: str) -> tuple[bool, str | None]:
    """One band's cutout from IRSA's copy of the MER mosaic (IBE cutout)."""
    url, error = _irsa_mosaic_url(tile_id, band_name)
    if url is None:
        return False, error
    query = urlencode({"center": f"{ra:.8f},{dec:.8f}", "size": f"{side_arcsec:g}arcsec"},
                      safe=",")
    try:
        _irsa_download(f"{url}?{query}", output_file)
    except Exception as exc:  # noqa: BLE001 - archive errors become the (ok, error) contract
        return False, f"IRSA cutout failed: {type(exc).__name__}: {exc}"
    if not (os.path.exists(output_file) and os.path.getsize(output_file) > 0):
        return False, "IRSA cutout is empty"
    return True, None


def euclid_tile(
    tile_index: str, row: Mapping[str, Any], *, refresh: bool = False,
) -> dict[str, Any]:
    """Resolve the Euclid product path, using the overlap cache first."""
    cached_path = overlap_root() / "euclid_vis_mosaics.json"
    if not refresh and cached_path.exists():
        try:
            payload = json.loads(cached_path.read_text(encoding="utf-8"))
            for candidate in payload.get("rows", []):
                if text_of(candidate.get("tile_index")) == tile_index and candidate.get("file_path"):
                    return jsonable(candidate)
        except (OSError, json.JSONDecodeError):
            pass

    escaped = tile_index.replace("'", "''")
    query = (
        "SELECT file_path, file_name, tile_index, instrument_name, filter_name, ra, dec "
        "FROM sedm.mosaic_product WHERE instrument_name = 'VIS' AND technique = 'IMAGE' "
        f"AND tile_index = '{escaped}'"
    )
    Euclid.ROW_LIMIT = -1
    job = Euclid.launch_job_async(query)
    if job is None:
        raise RuntimeError(f"Euclid archive returned no query job for tile {tile_index}")
    results = job.get_results()
    if results is None:
        raise RuntimeError(f"Euclid archive returned no results for tile {tile_index}")
    rows = table_rows(cast(Iterable[Any], results))
    if not rows:
        raise RuntimeError(f"Euclid archive has no VIS mosaic product for tile {tile_index}")
    return rows[0]


def euclid_product_path(tile: Mapping[str, Any]) -> str:
    """Join the archive directory and filename into the cutout product path."""
    path = text_of(tile.get("file_path"))
    filename = text_of(tile.get("file_name"))
    if path and filename and not path.rstrip("/").endswith(f"/{filename}"):
        return f"{path.rstrip('/')}/{filename}"
    return path


def euclid_tiles_covering(ra: float, dec: float, *, strict: bool = False) -> list[dict[str, Any]]:
    """Query Euclid for VIS mosaics whose archive footprint covers a point."""
    query = (
        "SELECT file_path, file_name, tile_index, instrument_name, filter_name, ra, dec "
        "FROM sedm.mosaic_product WHERE instrument_name = 'VIS' AND technique = 'IMAGE' "
        f"AND INTERSECTS(mosaic_product.fov, CIRCLE('ICRS', {ra:.10f}, {dec:.10f}, 0.0003)) = 1"
    )
    Euclid.ROW_LIMIT = -1
    job = Euclid.launch_job_async(query)
    if job is None:
        if strict:
            raise RuntimeError("Euclid coverage query returned no TAP job")
        return []
    results = job.get_results()
    if results is None:
        if strict:
            raise RuntimeError("Euclid coverage query returned no TAP results")
        return []
    return table_rows(cast(Iterable[Any], results))


def download_euclid_cutout(
    euclid_client: Any,
    *,
    file_path: str,
    tile_index: str,
    coordinate: Any,
    radius: Any,
    destination: Path,
) -> None:
    """Download a Euclid cutout, recovering extracted files from bad placeholders."""
    last_error = "archive returned no readable FITS file"
    for attempt in range(2):
        with contextlib.suppress(OSError):
            destination.unlink()
        result = euclid_client.get_cutout(
            file_path=file_path,
            instrument="VIS",
            id=tile_index,
            coordinate=coordinate,
            radius=radius,
            output_file=str(destination),
            verbose=True,
        )
        if downloaded_fits.is_readable_fits(destination):
            return
        try:
            downloaded_fits.copy_valid_fits(result, destination)
            if downloaded_fits.is_readable_fits(destination):
                return
        except RuntimeError as error:
            last_error = str(error)
        if result is None:
            last_error = "cutout client returned no file (archive request or network failed)"
        if attempt == 0:
            print("Euclid returned an invalid cutout file; retrying once")
    raise RuntimeError(f"Euclid archive did not return a readable VIS cutout: {last_error}")
