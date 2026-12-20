"""Downloading the pair of a location: one Euclid VIS cutout and every JWST filter on its own pixel grid."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits

from euclid_polish.catalog import jwst_downloads
from euclid_polish.eval.jwst_fields import locations, previews, registration, vis_cutout
from euclid_polish.eval.real_tiles import fits_images, pairs
from euclid_polish.io.archive_values import jsonable, safe_name, text_of, write_json


def download_and_align_pair(
    row: Mapping[str, Any],
    *,
    size_arcsec: float = 30.0,
    progress: Any | None = None,
) -> dict[str, Any]:
    """Download one Euclid field and all selected JWST filters atomically."""
    product_rows = [dict(product) for product in row.get("jwst_products", [])]
    if not product_rows:
        product_rows = [dict(row)]
    primary_row = product_rows[0]
    archive = text_of(primary_row.get("jwst_archive") or "esa").lower()
    tile_index = text_of(row.get("euclid_tile_index"))
    observation_id = text_of(primary_row.get("jwst_observation_id") or primary_row.get("jwst_obsid"))
    ra, dec = locations.field_coordinates(row)
    if not tile_index or not observation_id or ra is None or dec is None:
        raise ValueError("pair row needs Euclid tile, JWST observation id, and Euclid coordinates")
    if not 1.0 <= float(size_arcsec) <= 120.0:
        raise ValueError("size_arcsec must be between 1 and 120 arcsec")

    identifier = text_of(row.get("field_id")) or locations.field_id(
        archive, tile_index, observation_id, float(size_arcsec),
    )
    final_dir = pairs.pair_root() / identifier
    manifest_path = final_dir / "manifest.json"
    if manifest_path.exists():
        try:
            cached_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached_manifest = None
        if isinstance(cached_manifest, dict) and pairs.pair_is_usable(final_dir, cached_manifest):
            return cached_manifest
        # A previous archive response can be formally valid FITS but contain
        # only zeros when the requested center missed the tile footprint.
        shutil.rmtree(final_dir, ignore_errors=True)

    pairs.pair_root().mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix=f".{identifier}.", dir=pairs.pair_root()))
    try:
        temporary_dir.mkdir(parents=True, exist_ok=True)
        if progress:
            progress(1, len(product_rows) + 3, "checking Euclid VIS coverage")
        euclid_path = temporary_dir / "euclid_vis.fits"
        coordinate = SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")
        radius = (float(size_arcsec) / 2.0) * u.arcsec
        selected, selection = vis_cutout.vis_from_q1(
            ra, dec, float(size_arcsec), euclid_path, progress=progress,
            steps=len(product_rows) + 3)
        if selected is None and not selection["tried"]:
            # Outside every committed Q1 polygon: fall back to the archive's
            # own footprint search (INTERSECTS), still requiring full coverage.
            selected, selection = vis_cutout.vis_from_archive(
                row, tile_index, coordinate, radius, euclid_path, progress=progress,
                steps=len(product_rows) + 3)
        if selected is None:
            raise RuntimeError(
                "no Euclid VIS product fully covers this JWST location "
                f"({float(size_arcsec):g}″ box): " + "; ".join(selection["tried"][:4]))

        tile, file_path, euclid_data, euclid_header, euclid_wcs, euclid_hdu = selected

        jwst_bands: list[dict[str, Any]] = []
        jwst_errors: list[str] = []
        primary_data = primary_header = primary_wcs = primary_product = None
        primary_hdu = "PRIMARY"
        for product_index, product_row in enumerate(product_rows, start=1):
            product_archive = text_of(product_row.get("jwst_archive") or "esa").lower()
            product_observation = text_of(
                product_row.get("jwst_observation_id") or product_row.get("jwst_obsid"),
            )
            band = locations.jwst_filter_name(product_row) or f"JWST{product_index}"
            band_key = safe_name(band.lower())
            if progress:
                progress(
                    product_index + 2, len(product_rows) + 3,
                    f"downloading JWST {band} ({product_index}/{len(product_rows)})",
                )
            try:
                download_path = temporary_dir / f"jwst_download_{band_key}.fits"
                product_name = jwst_downloads.download_jwst(
                    product_archive, product_observation, download_path)
                jwst_data, jwst_header, jwst_wcs, jwst_hdu = fits_images.find_image(download_path)
                band = locations.jwst_header_filter(jwst_header, band)
                band_key = safe_name(band.lower())
                jwst_native, jwst_native_wcs = registration.native_sky_cutout(
                    jwst_data, jwst_wcs, coordinate, float(size_arcsec),
                )
                if not fits_images.has_signal(jwst_native):
                    raise RuntimeError("native-grid cutout has no non-zero pixels at this location")
                jwst_native_header = fits_images.primary_image_header(
                    jwst_header, jwst_native_wcs, product_name,
                    "JWST native-grid cutout; no resampling onto the Euclid grid",
                )
                relative_path = "jwst_native.fits" if not jwst_bands else f"jwst/{band_key}.fits"
                output_path = temporary_dir / relative_path
                output_path.parent.mkdir(parents=True, exist_ok=True)
                fits.PrimaryHDU(data=jwst_native, header=jwst_native_header).writeto(
                    output_path, overwrite=True, output_verify="silentfix",
                )
                metadata = fits_images.pixel_metadata(jwst_native, jwst_native_wcs, jwst_native_header)
                jwst_bands.append({
                    "key": f"jwst{len(jwst_bands)}",
                    "filter": band,
                    "archive": product_archive,
                    "observation_id": product_observation,
                    "product": product_name,
                    "instrument": text_of(product_row.get("jwst_instrument")) or "JWST imaging",
                    "file": relative_path,
                    "metadata": metadata,
                    "native_is_field_cutout": True,
                })
                if primary_data is None:
                    primary_data = jwst_native
                    primary_header = jwst_native_header
                    primary_wcs = jwst_native_wcs
                    primary_product, primary_hdu = product_name, jwst_hdu
            except Exception as exc:  # noqa: BLE001 - preserve other filters when one product is unavailable
                jwst_errors.append(f"{band}: {exc}")
        if not jwst_bands or primary_data is None or primary_header is None or primary_wcs is None:
            detail = "; ".join(jwst_errors[:3]) or "no usable JWST science product"
            raise RuntimeError(f"no JWST filter could be downloaded for this location: {detail}")

        euclid_png = temporary_dir / "euclid_vis.png"
        jwst_png = temporary_dir / "jwst_native.png"
        euclid_display = previews.write_display_png(euclid_data, euclid_png, (0.40, 0.76, 1.0))
        jwst_display = previews.write_display_png(primary_data, jwst_png, (1.0, 0.69, 0.28))
        if progress:
            progress(len(product_rows) + 3, len(product_rows) + 3, "publishing complete location")

        manifest = {
            "version": 3,
            "field_id": identifier,
            "euclid_vis_tile_index": text_of(tile.get("tile_index")) or tile_index,
            "euclid_selection": selection,
            "jwst_archive": archive,
            "jwst_observation_id": observation_id,
            "jwst_product": primary_product,
            "jwst_instrument": text_of(primary_row.get("jwst_instrument")) or "JWST imaging",
            "jwst_filters": ", ".join(entry["filter"] for entry in jwst_bands),
            "jwst_bands": jwst_bands,
            "jwst_download_errors": jwst_errors,
            "euclid_tile_index": tile_index,
            "euclid_file_name": text_of(tile.get("file_name") or row.get("euclid_file_name")),
            "euclid_product": text_of(tile.get("file_name") or row.get("euclid_file_name")),
            "target_name": text_of(row.get("jwst_target_name")),
            "ra_deg": ra,
            "dec_deg": dec,
            "size_arcsec": float(size_arcsec),
            "shape": list(euclid_data.shape),
            "jwst_native_is_field_cutout": True,
            "euclid_hdu": euclid_hdu,
            "jwst_hdu": primary_hdu,
            "euclid_metadata": fits_images.pixel_metadata(euclid_data, euclid_wcs, euclid_header),
            "jwst_metadata": fits_images.pixel_metadata(primary_data, primary_wcs, primary_header),
            "alignment": {
                "method": "native WCS cutout",
                "target_grid": "each instrument native pixel grid",
                "source_units": text_of(primary_header.get("BUNIT")) or "archive header not specified",
                "target_units": text_of(euclid_header.get("BUNIT")) or "archive header not specified",
            },
            "display": {"euclid": euclid_display, "jwst": jwst_display},
            "files": {
                "euclid": "euclid_vis.fits",
                "jwst_native": "jwst_native.fits",
                "euclid_png": "euclid_vis.png",
                "jwst_png": "jwst_native.png",
            },
            "source_row": jsonable(dict(primary_row)),
            "source_products": jsonable(product_rows),
        }
        write_json(temporary_dir / "manifest.json", manifest)
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary_dir, final_dir)
        return manifest
    except Exception:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise


def download_remaining_locations(
    *,
    size_arcsec: float = 30.0,
    progress: Any | None = None,
) -> dict[str, Any]:
    """Save every remaining usable location, sequentially and cache-first.

    A single location can contain several JWST filters, so this deliberately
    calls :func:`download_and_align_pair` once per location rather than once
    per archive row.  Known blank/no-coverage positions are skipped; all
    other locations are checked again by the download path and a failure at
    one position never prevents later locations from being tried.
    """
    if not 1.0 <= float(size_arcsec) <= 120.0:
        raise ValueError("size_arcsec must be between 1 and 120 arcsec")

    groups, _ = locations.location_groups()
    saved = [row for row in groups if row.get("available")]
    no_coverage = [
        row for row in groups
        if not row.get("available") and row.get("euclid_coverage_status") == "not_covered"
    ]
    candidates = [
        row for row in groups
        if not row.get("available") and row.get("euclid_coverage_status") != "not_covered"
    ]
    downloaded: list[dict[str, str]] = []
    failed: list[dict[str, str]] = []
    total = len(candidates)
    if progress:
        progress(0, total, "preparing remaining sky locations")

    for number, row in enumerate(candidates, start=1):
        identifier = text_of(row.get("field_id"))
        target = text_of(row.get("jwst_target_name")) or identifier
        if progress:
            progress(number - 1, total, f"location {number}/{total}: {target}")
        print(f"Downloading location {number}/{total}: {target}")
        try:
            download_and_align_pair(row, size_arcsec=size_arcsec)
            downloaded.append({"field_id": identifier, "target_name": target})
            print(f"Saved location {number}/{total}: {target}")
        except Exception as exc:  # noqa: BLE001 - a later location may still work
            failed.append({"field_id": identifier, "target_name": target, "error": str(exc)})
            print(f"Skipped failed location {number}/{total}: {target}: {exc}")
        if progress:
            progress(number, total, f"completed location {number}/{total}: {target}")

    return {
        "location_count": len(groups),
        "already_saved_count": len(saved),
        "known_no_coverage_count": len(no_coverage),
        "attempted_count": total,
        "downloaded_count": len(downloaded),
        "failed_count": len(failed),
        "downloaded": downloaded,
        "failed": failed,
    }
