"""Downloading the pair of a location: one Euclid VIS cutout and every JWST filter on its own pixel grid."""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from astropy.coordinates import SkyCoord

from euclid_polish_lab.catalog import jwst_downloads
from euclid_polish_lab.eval.jwst_fields import locations, previews, registration, vis_cutout
from euclid_polish_lab.eval.jwst_fields.pair_folder import new_pair_folder, usable_manifest
from euclid_polish_lab.eval.jwst_fields.sky_image import Progress, SkyImage, no_progress
from euclid_polish_lab.eval.real_tiles import fits_images, pairs
from euclid_polish_lab.io.archive_values import jsonable, safe_name, text_of, write_json

#: JWST products without an instrument name are listed under this one.
_UNNAMED_INSTRUMENT = "JWST imaging"
_NO_UNIT = "archive header not specified"


@dataclass(frozen=True)
class _PairRequest:
    """One location to save: its row, its JWST products (the first names the pair) and the box on the sky."""

    row: Mapping[str, Any]
    products: list[dict[str, Any]]
    archive: str
    observation_id: str
    tile_index: str
    ra: float
    dec: float
    size_arcsec: float

    @classmethod
    def of(cls, row: Mapping[str, Any], size_arcsec: float) -> _PairRequest:
        products = [dict(product) for product in row.get("jwst_products", [])] or [dict(row)]
        archive, observation_id = _product_source(products[0])
        tile_index = text_of(row.get("euclid_tile_index"))
        ra, dec = locations.field_coordinates(row)
        if not tile_index or not observation_id or ra is None or dec is None:
            raise ValueError("pair row needs Euclid tile, JWST observation id, and Euclid coordinates")
        if not 1.0 <= float(size_arcsec) <= 120.0:
            raise ValueError("size_arcsec must be between 1 and 120 arcsec")
        return cls(row, products, archive, observation_id, tile_index, ra, dec, float(size_arcsec))

    @property
    def identifier(self) -> str:
        return text_of(self.row.get("field_id")) or locations.field_id(
            self.archive, self.tile_index, self.observation_id, self.size_arcsec)

    @property
    def coordinate(self) -> SkyCoord:
        return SkyCoord(ra=self.ra, dec=self.dec, unit="deg", frame="icrs")

    @property
    def steps(self) -> int:
        """Progress steps: the coverage check, the VIS cutout, one per JWST product and the publishing."""
        return len(self.products) + 3


@dataclass(frozen=True)
class _JwstBand:
    """One saved JWST filter: its entry in the manifest and its image."""

    entry: dict[str, Any]
    image: SkyImage


def _product_source(product: Mapping[str, Any]) -> tuple[str, str]:
    """The archive and the observation id of one JWST product."""
    return (text_of(product.get("jwst_archive") or "esa").lower(),
            text_of(product.get("jwst_observation_id") or product.get("jwst_obsid")))


def _find_vis(request: _PairRequest, destination: Path, progress: Progress | None) -> vis_cutout.VisSearch:
    search = vis_cutout.vis_from_q1(
        request.ra, request.dec, request.size_arcsec, destination, progress=progress, steps=request.steps)
    if search.cutout is None and not search.tried:
        # Outside every committed Q1 polygon: fall back to the archive's
        # own footprint search (INTERSECTS), still requiring full coverage.
        search = vis_cutout.vis_from_archive(
            request.row, request.tile_index, request.ra, request.dec, request.size_arcsec, destination,
            progress=progress, steps=request.steps)
    return search


def _field_cutout(source: SkyImage, request: _PairRequest, product_name: str) -> SkyImage:
    """The box of the pair cut out of a JWST product on the product's own pixel grid."""
    data, wcs = registration.native_sky_cutout(
        source.data, source.wcs, request.coordinate, request.size_arcsec)
    if not fits_images.has_signal(data):
        raise RuntimeError("native-grid cutout has no non-zero pixels at this location")
    header = fits_images.primary_image_header(
        source.header, wcs, product_name, "JWST native-grid cutout; no resampling onto the Euclid grid")
    return SkyImage(data, header, wcs, source.hdu_name)


def _save_jwst_bands(
    request: _PairRequest, directory: Path, tick: Progress,
) -> tuple[list[_JwstBand], list[str]]:
    """Download every JWST product of the pair; the filters that failed are returned as messages, because one
    missing product must not cost the others."""
    bands: list[_JwstBand] = []
    errors: list[str] = []
    for number, product in enumerate(request.products, start=1):
        archive, observation_id = _product_source(product)
        band = locations.jwst_filter_name(product) or f"JWST{number}"
        tick(number + 2, request.steps, f"downloading JWST {band} ({number}/{len(request.products)})")
        try:
            download_path = directory / f"jwst_download_{safe_name(band.lower())}.fits"
            product_name = jwst_downloads.download_jwst(archive, observation_id, download_path)
            source = SkyImage.read(download_path)
            band = locations.jwst_header_filter(source.header, band)
            image = _field_cutout(source, request, product_name)
            relative = f"jwst/{safe_name(band.lower())}.fits" if bands else "jwst_native.fits"
            (directory / relative).parent.mkdir(parents=True, exist_ok=True)
            image.write(directory / relative)
            bands.append(_JwstBand({
                "key": f"jwst{len(bands)}",
                "filter": band,
                "archive": archive,
                "observation_id": observation_id,
                "product": product_name,
                "instrument": text_of(product.get("jwst_instrument")) or _UNNAMED_INSTRUMENT,
                "file": relative,
                "metadata": image.metadata(),
                "native_is_field_cutout": True,
            }, image))
        except Exception as exc:  # noqa: BLE001 - preserve other filters when one product is unavailable
            errors.append(f"{band}: {exc}")
    return bands, errors


def _pair_manifest(request: _PairRequest, vis: vis_cutout.VisCutout, selection: dict[str, Any],
                   bands: list[_JwstBand], errors: list[str],
                   display: dict[str, dict[str, float]]) -> dict[str, Any]:
    row, primary, first = request.row, request.products[0], bands[0]
    euclid_file = text_of(vis.tile.get("file_name") or row.get("euclid_file_name"))
    return {
        "version": 3,
        "field_id": request.identifier,
        "euclid_vis_tile_index": text_of(vis.tile.get("tile_index")) or request.tile_index,
        "euclid_selection": selection,
        "jwst_archive": request.archive,
        "jwst_observation_id": request.observation_id,
        "jwst_product": first.entry["product"],
        "jwst_instrument": text_of(primary.get("jwst_instrument")) or _UNNAMED_INSTRUMENT,
        "jwst_filters": ", ".join(band.entry["filter"] for band in bands),
        "jwst_bands": [band.entry for band in bands],
        "jwst_download_errors": errors,
        "euclid_tile_index": request.tile_index,
        "euclid_file_name": euclid_file,
        "euclid_product": euclid_file,
        "target_name": text_of(row.get("jwst_target_name")),
        "ra_deg": request.ra,
        "dec_deg": request.dec,
        "size_arcsec": request.size_arcsec,
        "shape": list(vis.image.data.shape),
        "jwst_native_is_field_cutout": True,
        "euclid_hdu": vis.image.hdu_name,
        "jwst_hdu": first.image.hdu_name,
        "euclid_metadata": vis.image.metadata(),
        "jwst_metadata": first.image.metadata(),
        "alignment": {
            "method": "native WCS cutout",
            "target_grid": "each instrument native pixel grid",
            "source_units": text_of(first.image.header.get("BUNIT")) or _NO_UNIT,
            "target_units": text_of(vis.image.header.get("BUNIT")) or _NO_UNIT,
        },
        "display": display,
        "files": {
            "euclid": "euclid_vis.fits",
            "jwst_native": "jwst_native.fits",
            "euclid_png": "euclid_vis.png",
            "jwst_png": "jwst_native.png",
        },
        "source_row": jsonable(dict(primary)),
        "source_products": jsonable(request.products),
    }


def download_and_align_pair(
    row: Mapping[str, Any],
    *,
    size_arcsec: float = 30.0,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Download one Euclid field and all selected JWST filters atomically."""
    tick = progress or no_progress
    request = _PairRequest.of(row, size_arcsec)
    final_dir = pairs.pair_root() / request.identifier
    if (final_dir / "manifest.json").exists():
        saved = usable_manifest(final_dir)
        if saved is not None:
            return saved
        # A previous archive response can be formally valid FITS but contain
        # only zeros when the requested center missed the tile footprint.
        shutil.rmtree(final_dir, ignore_errors=True)
    with new_pair_folder(request.identifier) as directory:
        tick(1, request.steps, "checking Euclid VIS coverage")
        search = _find_vis(request, directory / "euclid_vis.fits", progress)
        if search.cutout is None:
            raise RuntimeError(
                "no Euclid VIS product fully covers this JWST location "
                f"({request.size_arcsec:g}″ box): " + "; ".join(search.tried[:4]))
        bands, errors = _save_jwst_bands(request, directory, tick)
        if not bands:
            detail = "; ".join(errors[:3]) or "no usable JWST science product"
            raise RuntimeError(f"no JWST filter could be downloaded for this location: {detail}")
        display = {
            "euclid": previews.write_display_png(
                search.cutout.image.data, directory / "euclid_vis.png", (0.40, 0.76, 1.0)),
            "jwst": previews.write_display_png(
                bands[0].image.data, directory / "jwst_native.png", (1.0, 0.69, 0.28)),
        }
        tick(request.steps, request.steps, "publishing complete location")
        manifest = _pair_manifest(request, search.cutout, search.selection, bands, errors, display)
        write_json(directory / "manifest.json", manifest)
    return manifest


def download_remaining_locations(
    *,
    size_arcsec: float = 30.0,
    progress: Progress | None = None,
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

    tick = progress or no_progress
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
    tick(0, total, "preparing remaining sky locations")

    for number, row in enumerate(candidates, start=1):
        identifier = text_of(row.get("field_id"))
        target = text_of(row.get("jwst_target_name")) or identifier
        tick(number - 1, total, f"location {number}/{total}: {target}")
        print(f"Downloading location {number}/{total}: {target}")
        try:
            download_and_align_pair(row, size_arcsec=size_arcsec)
            downloaded.append({"field_id": identifier, "target_name": target})
            print(f"Saved location {number}/{total}: {target}")
        except Exception as exc:  # noqa: BLE001 - a later location may still work
            failed.append({"field_id": identifier, "target_name": target, "error": str(exc)})
            print(f"Skipped failed location {number}/{total}: {target}: {exc}")
        tick(number, total, f"completed location {number}/{total}: {target}")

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
