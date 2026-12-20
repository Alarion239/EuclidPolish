"""A pair of a NEXUS cutout and the Euclid VIS cutout of the same position."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from euclid_polish.eval.jwst_fields import nexus_mosaics, previews, vis_cutout
from euclid_polish.eval.real_tiles import fits_images, pairs
from euclid_polish.io.archive_values import write_json


def download_nexus_pair(
    *,
    ra: float,
    dec: float,
    filter_name: str,
    size_arcsec: float = 30.0,
    progress: Any | None = None,
) -> dict[str, Any]:
    """Cache one NEXUS native cutout beside Euclid VIS at the same ICRS point.

    NEXUS's full science mosaic remains a source cache; only the selected
    cutout is published to the paired viewer.  This keeps the native JWST grid
    intact while the companion Euclid cutout is independently fetched from the
    Euclid archive.
    """
    filter_name = filter_name.upper().strip()
    if filter_name not in nexus_mosaics.PRODUCTS:
        raise ValueError("NEXUS filter must be F200W or F444W")
    if not (0.0 <= float(ra) < 360.0 and -90.0 <= float(dec) <= 90.0):
        raise ValueError("NEXUS coordinates are outside the ICRS sky range")
    if not 1.0 <= float(size_arcsec) <= 120.0:
        raise ValueError("NEXUS cutout size must be between 1 and 120 arcsec")
    identifier = nexus_mosaics.nexus_pair_id(ra, dec, filter_name, size_arcsec)
    final_dir = pairs.pair_root() / identifier
    manifest_file = final_dir / "manifest.json"
    if manifest_file.exists():
        try:
            existing = json.loads(manifest_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = None
        if isinstance(existing, dict) and pairs.pair_is_usable(final_dir, existing):
            return existing

    pairs.pair_root().mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix=f".{identifier}.", dir=pairs.pair_root()))
    try:
        mosaic = nexus_mosaics.download_mosaic(filter_name, progress=progress)
        if progress:
            progress(1, 4, f"cropping NEXUS {filter_name} at selected sky position")
        jwst_dir = temporary_dir / "jwst"
        jwst_dir.mkdir()
        jwst_relative = f"jwst/{filter_name.lower()}.fits"
        jwst_path = temporary_dir / jwst_relative
        jwst_data, jwst_header, jwst_wcs = nexus_mosaics.write_cutout(
            mosaic, ra=ra, dec=dec, size_arcsec=size_arcsec, destination=jwst_path,
        )

        euclid_path = temporary_dir / "euclid_vis.fits"
        if progress:
            progress(2, 4, "downloading matching Euclid VIS cutout")
        # The Q1 tile whose polygon contains the point and whose cutout
        # observes the whole box (observed tiles first, deepest inside first).
        selected, selection = vis_cutout.vis_from_q1(
            float(ra), float(dec), float(size_arcsec), euclid_path, progress=progress, steps=4)
        if selected is None:
            raise RuntimeError(
                "matching Euclid VIS cutout unavailable: no Q1 tile fully covers the "
                f"{float(size_arcsec):g}″ box ("
                + ("; ".join(selection["tried"][:4]) or "outside the Q1 MER footprints") + ")")
        _tile_row, _path, euclid_data, euclid_header, euclid_wcs, _hdu = selected
        if progress:
            progress(3, 4, "writing native-grid comparison previews")
        euclid_display = previews.write_display_png(
            euclid_data, temporary_dir / "euclid_vis.png", (0.45, 0.72, 1.0))
        jwst_display = previews.write_display_png(
            jwst_data, temporary_dir / "jwst_native.png", (0.94, 0.94, 0.94))
        product = nexus_mosaics.PRODUCTS[filter_name]
        manifest = {
            "field_id": identifier,
            "source": "NEXUS QDR",
            "target_name": f"NEXUS Deep Ep05 · {filter_name}",
            "ra_deg": float(ra), "dec_deg": float(dec), "size_arcsec": float(size_arcsec),
            "jwst_archive": "nexus-qdr",
            "jwst_observation_id": f"nexus-central-deep-ep05-{filter_name.lower()}",
            "jwst_product": str(product["filename"]), "jwst_filters": filter_name,
            "jwst_native_is_field_cutout": True,
            "euclid_vis_tile_index": selection["tile"],
            "euclid_selection": selection,
            "euclid_product": "VIS archive cutout",
            "alignment": {
                "method": "shared ICRS centre; native grids retained",
                "target_grid": "Euclid VIS for LR/SR; native NEXUS WCS for JWST",
                "source_units": str(jwst_header.get("BUNIT", "")),
                "target_units": str(euclid_header.get("BUNIT", "")),
            },
            "display": {"euclid": euclid_display, "jwst": jwst_display},
            "files": {
                "euclid": "euclid_vis.fits", "euclid_png": "euclid_vis.png",
                "jwst_native": jwst_relative, "jwst_png": "jwst_native.png",
            },
            "euclid_metadata": fits_images.pixel_metadata(euclid_data, euclid_wcs, euclid_header),
            "jwst_metadata": fits_images.pixel_metadata(jwst_data, jwst_wcs, jwst_header),
            "jwst_bands": [{
                "key": filter_name.lower(), "filter": filter_name, "file": jwst_relative,
                "product": str(product["filename"]), "native_is_field_cutout": True,
                "metadata": fits_images.pixel_metadata(jwst_data, jwst_wcs, jwst_header),
            }],
            "provenance": {
                "nexus_qdr_url": f"{nexus_mosaics.RELEASE_URL}/{product['filename']}",
                "nexus_pixel_scale_mas": product["pixel_scale_mas"],
                "release": "NEXUS Deep Epoch 05 quick data release",
            },
        }
        write_json(temporary_dir / "manifest.json", manifest)
        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.replace(temporary_dir, final_dir)
        if progress:
            progress(4, 4, "NEXUS × Euclid comparison saved")
        return manifest
    except Exception:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise
