"""A pair of a NEXUS cutout and the Euclid VIS cutout of the same position."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from euclid_polish_lab.eval.jwst_fields import nexus_mosaics, previews, vis_cutout
from euclid_polish_lab.eval.jwst_fields.pair_folder import new_pair_folder, usable_manifest
from euclid_polish_lab.eval.jwst_fields.sky_image import Progress, SkyImage, no_progress
from euclid_polish_lab.eval.real_tiles import pairs
from euclid_polish_lab.io.archive_values import write_json


@dataclass(frozen=True)
class _NexusRequest:
    """One position to compare: the NEXUS filter and the box on the sky."""

    filter_name: str
    ra: float
    dec: float
    size_arcsec: float

    @property
    def identifier(self) -> str:
        return nexus_mosaics.nexus_pair_id(self.ra, self.dec, self.filter_name, self.size_arcsec)

    @property
    def jwst_file(self) -> str:
        return f"jwst/{self.filter_name.lower()}.fits"


def _nexus_request(filter_name: str, ra: float, dec: float, size_arcsec: float) -> _NexusRequest:
    if filter_name not in nexus_mosaics.PRODUCTS:
        raise ValueError("NEXUS filter must be F200W or F444W")
    if not (0.0 <= float(ra) < 360.0 and -90.0 <= float(dec) <= 90.0):
        raise ValueError("NEXUS coordinates are outside the ICRS sky range")
    if not 1.0 <= float(size_arcsec) <= 120.0:
        raise ValueError("NEXUS cutout size must be between 1 and 120 arcsec")
    return _NexusRequest(filter_name, float(ra), float(dec), float(size_arcsec))


def _find_vis(request: _NexusRequest, destination: Path,
              progress: Progress | None) -> tuple[SkyImage, dict[str, Any]]:
    """The VIS cutout of the position and how it was selected: from the Q1 tile whose polygon contains the
    point and whose cutout observes the whole box (observed tiles first, deepest inside first)."""
    search = vis_cutout.vis_from_q1(
        request.ra, request.dec, request.size_arcsec, destination, progress=progress, steps=4)
    if search.cutout is None:
        raise RuntimeError(
            "matching Euclid VIS cutout unavailable: no Q1 tile fully covers the "
            f"{request.size_arcsec:g}″ box ("
            + ("; ".join(search.tried[:4]) or "outside the Q1 MER footprints") + ")")
    return search.cutout.image, search.selection


def _nexus_manifest(request: _NexusRequest, jwst: SkyImage, vis: SkyImage, selection: dict[str, Any],
                    display: dict[str, dict[str, float]]) -> dict[str, Any]:
    filter_name = request.filter_name
    product = nexus_mosaics.PRODUCTS[filter_name]
    product_name = str(product["filename"])
    return {
        "field_id": request.identifier,
        "source": "NEXUS QDR",
        "target_name": f"NEXUS Deep Ep05 · {filter_name}",
        "ra_deg": request.ra, "dec_deg": request.dec, "size_arcsec": request.size_arcsec,
        "jwst_archive": "nexus-qdr",
        "jwst_observation_id": f"nexus-central-deep-ep05-{filter_name.lower()}",
        "jwst_product": product_name, "jwst_filters": filter_name,
        "jwst_native_is_field_cutout": True,
        "euclid_vis_tile_index": selection["tile"],
        "euclid_selection": selection,
        "euclid_product": "VIS archive cutout",
        "alignment": {
            "method": "shared ICRS centre; native grids retained",
            "target_grid": "Euclid VIS for LR/SR; native NEXUS WCS for JWST",
            "source_units": str(jwst.header.get("BUNIT", "")),
            "target_units": str(vis.header.get("BUNIT", "")),
        },
        "display": display,
        "files": {
            "euclid": "euclid_vis.fits", "euclid_png": "euclid_vis.png",
            "jwst_native": request.jwst_file, "jwst_png": "jwst_native.png",
        },
        "euclid_metadata": vis.metadata(),
        "jwst_metadata": jwst.metadata(),
        "jwst_bands": [{
            "key": filter_name.lower(), "filter": filter_name, "file": request.jwst_file,
            "product": product_name, "native_is_field_cutout": True,
            "metadata": jwst.metadata(),
        }],
        "provenance": {
            "nexus_qdr_url": f"{nexus_mosaics.RELEASE_URL}/{product['filename']}",
            "nexus_pixel_scale_mas": product["pixel_scale_mas"],
            "release": "NEXUS Deep Epoch 05 quick data release",
        },
    }


def download_nexus_pair(
    *,
    ra: float,
    dec: float,
    filter_name: str,
    size_arcsec: float = 30.0,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Cache one NEXUS native cutout beside Euclid VIS at the same ICRS point.

    NEXUS's full science mosaic remains a source cache; only the selected
    cutout is published to the paired viewer.  This keeps the native JWST grid
    intact while the companion Euclid cutout is independently fetched from the
    Euclid archive.
    """
    tick = progress or no_progress
    request = _nexus_request(filter_name.upper().strip(), ra, dec, size_arcsec)
    final_dir = pairs.pair_root() / request.identifier
    saved = usable_manifest(final_dir)
    if saved is not None:
        return saved
    with new_pair_folder(request.identifier) as directory:
        mosaic = nexus_mosaics.download_mosaic(request.filter_name, progress=progress)
        tick(1, 4, f"cropping NEXUS {request.filter_name} at selected sky position")
        (directory / "jwst").mkdir()
        jwst = nexus_mosaics.write_cutout(
            mosaic, ra=request.ra, dec=request.dec, size_arcsec=request.size_arcsec,
            destination=directory / request.jwst_file)
        tick(2, 4, "downloading matching Euclid VIS cutout")
        vis, selection = _find_vis(request, directory / "euclid_vis.fits", progress)
        tick(3, 4, "writing native-grid comparison previews")
        display = {
            "euclid": previews.write_display_png(vis.data, directory / "euclid_vis.png", (0.45, 0.72, 1.0)),
            "jwst": previews.write_display_png(jwst.data, directory / "jwst_native.png", (0.94, 0.94, 0.94)),
        }
        manifest = _nexus_manifest(request, jwst, vis, selection, display)
        write_json(directory / "manifest.json", manifest)
        if final_dir.exists():
            shutil.rmtree(final_dir)
    tick(4, 4, "NEXUS × Euclid comparison saved")
    return manifest
