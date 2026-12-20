"""``nexus-field``: one NEXUS mosaic covered with 255 × 255 tiles of Euclid."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any

from euclid_polish.config import Config
from euclid_polish.eval.real_tiles import (
    nexus,
)
from euclid_polish.image.wcs_keywords import celestial_wcs_keywords, scaled_wcs_keywords
from euclid_polish.web.viewer.collection import Collection, ViewerError
from euclid_polish.web.viewer.display import BAND_NAMES, plain_label, robust_display_scale
from euclid_polish.web.viewer.headers import UNIT_ALIASES, unit_from_header
from euclid_polish.web.viewer.saved_images import (
    FIELD_ID,
    blur_to_sr_pixel,
    lr_wcs,
    manifest_position,
    product_path,
    read_cube,
    read_cube_and_header,
)


def _field_manifest(params: dict[str, str]) -> tuple[dict[str, Any], str]:
    identifier = (params.get("field") or "").strip()
    if not FIELD_ID.fullmatch(identifier):
        raise ViewerError(404, "NEXUS tiled field not found")
    manifest = nexus.read_field_manifest(identifier)
    if manifest is None:
        raise ViewerError(404, "NEXUS tiled field not found")
    return manifest, str(nexus.nexus_field_root() / identifier)


def _jwst_unit(tiles: list[Any]) -> str:
    """NEXUS NIRCam mosaics are MJy/sr; trust a tile's recorded unit first."""
    for tile in tiles:
        metadata = tile.get("jwst_metadata", {}) if isinstance(tile, Mapping) else {}
        recorded = str((metadata or {}).get("units") or "").strip()
        if recorded:
            return UNIT_ALIASES.get("".join(recorded.lower().split()), recorded)
    return "MJy/sr"


def _meta(params: dict[str, str]) -> dict[str, Any]:
    manifest, directory = _field_manifest(params)
    tiles = manifest.get("tiles", [])
    if not isinstance(tiles, list) or not tiles:
        raise ViewerError(404, "NEXUS tiled field has no covered Euclid tiles")

    def _available_tiers(tile: Mapping[str, Any]) -> list[str]:
        lr_file = tile.get("lr_file")
        inference = tile.get("inference", {})
        files = inference.get("files", {}) if isinstance(inference, Mapping) else {}
        sr_file = files.get("starfull") if isinstance(files, Mapping) else None
        has_registered_lr = (
            isinstance(lr_file, str) and os.path.isfile(os.path.join(directory, lr_file))
        )
        has_sr = (
            isinstance(sr_file, str) and os.path.isfile(os.path.join(directory, sr_file))
        )
        tiers = ["lr"]
        if has_registered_lr or has_sr:
            tiers.append("sr")
        tiers.extend(("jwst", "jwst_blur"))
        return tiers

    jwst_unit = _jwst_unit(tiles)
    identifier = str(manifest.get("field_id") or "nexus")
    return {
        "count": len(tiles),
        "tiers": [
            {"key": "lr", "label": "LR · Euclid · 255 px", "unit": "e-"},
            {"key": "sr", "label": "SR", "unit": "e-"},
            {"key": "jwst", "label": f"NEXUS {manifest.get('filter') or 'JWST'} (native)",
             "unit": jwst_unit},
            {"key": "jwst_blur", "label": "JWST · Gaussian blur · FWHM 1 SR px",
             "unit": jwst_unit},
        ],
        "default_tier": "lr",
        "band_names": list(BAND_NAMES),
        "color_label": "Euclid colour",
        "missing_tier_labels": {"sr": "Generate SR"},
        "transfer_groups": ["euclid", "jwst"],
        "objects": [{
            "id": f"{identifier}/{int(tile.get('index', index)):04d}",
            **manifest_position(tile),
            "label": (
                f"{index} · RA {float(tile.get('ra_deg', 0.0)):.5f}, "
                f"Dec {float(tile.get('dec_deg', 0.0)):.5f}"
            ),
            "tiers": _available_tiers(tile),
            "jwst_bands": [str(manifest.get("filter") or "JWST")],
        } for index, tile in enumerate(tiles) if isinstance(tile, Mapping)],
    }


def _cube(index: int, tier: str, params: dict[str, str]):
    manifest, directory = _field_manifest(params)
    tiles = manifest.get("tiles", [])
    if not isinstance(tiles, list) or not 0 <= index < len(tiles):
        raise ViewerError(404, "NEXUS tiled field index out of range")
    tile = tiles[index]
    if not isinstance(tile, Mapping):
        raise ViewerError(404, "NEXUS tile is invalid")
    lr_source = tile.get("lr_file") or tile.get("euclid_file")
    if tier == "lr":
        cube, header = read_cube_and_header(product_path(directory, lr_source))
        bands = list(BAND_NAMES[:cube.shape[-1]])
        return cube, {
            "label": "LR · Euclid VIS+Y+J+H · matched 255 × 255 tile" if len(bands) == 4
            else "Euclid VIS · matched 255 × 255 tile",
            "asinh": float(Config.STRETCH_SCALE_E),
            "pixscale": float(Config.VIS_PIXEL_SCALE_ARCSEC),
            # The registered NEXUS Euclid cube is already in the same raw
            # electron units as the real-tile LR in Sky › Targets.  Do not
            # apply the archive-only robust scale here: it made faint
            # background/noise much brighter before the shared asinh clip.
            "bands": bands,
            "transfer_group": "euclid",
            "unit": "e-",
            "wcs": celestial_wcs_keywords(header),
        }
    if tier == "sr":
        inference = tile.get("inference", {}) if isinstance(tile, Mapping) else {}
        files = inference.get("files", {}) if isinstance(inference, Mapping) else {}
        source = files.get("starfull") if isinstance(files, Mapping) else None
        if not isinstance(source, str) or not source:
            raise ViewerError(404, "The starfull inference is not available for this NEXUS tile")
        cube = read_cube(product_path(directory, source))
        return cube, {
            "label": plain_label(str(inference.get("combiner_label") or "SR")),
            "asinh": float(Config.STRETCH_SCALE_E),
            "pixscale": float(inference.get("pixel_scale_arcsec") or Config.DEFAULT_PIXEL_SCALE),
            "bands": list(BAND_NAMES[:cube.shape[-1]]),
            "transfer_group": "euclid",
            "unit": "e-",
            # SR grid = the tile's LR grid magnified ×2 (one consistent rule).
            "wcs": scaled_wcs_keywords(lr_wcs(directory, lr_source), 2),
        }
    if tier in {"jwst", "jwst_blur"}:
        cube, header = read_cube_and_header(product_path(directory, tile.get("jwst_file")))
        metadata = tile.get("jwst_metadata", {}) if isinstance(tile, Mapping) else {}
        scales = metadata.get("pixel_scale_arcsec", []) if isinstance(metadata, Mapping) else []
        scale = float(scales[0]) if isinstance(scales, list) and scales else 0.0
        result = cube, {
            "label": f"NEXUS native · {manifest.get('filter') or 'JWST'}",
            "asinh": 100.0, "pixscale": scale if math.isfinite(scale) else 0.0,
            "bands": [str(manifest.get("filter") or "JWST")],
            "display_scale": robust_display_scale(cube),
            "transfer_group": "jwst",
            "unit": unit_from_header(header, default=_jwst_unit([tile])),
            "wcs": celestial_wcs_keywords(header),
        }
        if tier == "jwst_blur":
            inference = tile.get("inference", {}) if isinstance(tile, Mapping) else {}
            sr_scale = float(
                inference.get("pixel_scale_arcsec") or Config.DEFAULT_PIXEL_SCALE
            ) if isinstance(inference, Mapping) else float(Config.DEFAULT_PIXEL_SCALE)
            return blur_to_sr_pixel(*result, sr_pixel_scale_arcsec=sr_scale)
        return result
    raise ViewerError(400, "bad NEXUS tiled-field tier")


COLLECTION = Collection("nexus-field", _meta, _cube)
