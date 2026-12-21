"""``nexus-field``: one NEXUS mosaic covered with 255 × 255 tiles of Euclid."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from euclid_polish_lab.eval.real_tiles import nexus
from euclid_polish_lab.image.wcs_keywords import celestial_wcs_keywords, scaled_wcs_keywords
from euclid_polish_lab.web.viewer.collection import Collection, Params, Served, ViewerError, item_at
from euclid_polish_lab.web.viewer.display import (
    ASINH_KNEE_E,
    BAND_NAMES,
    LR_PIXEL_SCALE,
    SR_PIXEL_SCALE,
    plain_label,
    robust_display_scale,
)
from euclid_polish_lab.web.viewer.headers import unit_from_header, unit_name
from euclid_polish_lab.web.viewer.saved_images import (
    FIELD_ID,
    blur_to_sr_pixel,
    jwst_pixel_scale,
    lr_wcs,
    manifest_position,
    product_path,
    read_cube_and_header,
)


def _field_manifest(params: Params) -> tuple[dict[str, Any], str]:
    """``(manifest, folder)`` of the field in the request."""
    identifier = (params.get("field") or "").strip()
    manifest = nexus.read_field_manifest(identifier) if FIELD_ID.fullmatch(identifier) else None
    if manifest is None:
        raise ViewerError(404, "NEXUS tiled field not found")
    return manifest, str(nexus.nexus_field_root() / identifier)


def _part(record: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """The mapping under ``key`` of a manifest record, empty when it holds none."""
    value = record.get(key)
    return value if isinstance(value, Mapping) else {}


def _jwst_unit(tiles: Sequence[Any]) -> str:
    """The unit on record for the JWST images of the tiles; the NIRCam mosaics of NEXUS are in MJy/sr."""
    for tile in tiles:
        if not isinstance(tile, Mapping):
            continue
        recorded = str(_part(tile, "jwst_metadata").get("units") or "").strip()
        if recorded:
            return unit_name(recorded, recorded)
    return "MJy/sr"


def _filter(manifest: Mapping[str, Any]) -> str:
    return str(manifest.get("filter") or "JWST")


def _sr_file(tile: Mapping[str, Any]) -> str | None:
    source = _part(_part(tile, "inference"), "files").get("starfull")
    return source if isinstance(source, str) and source else None


def _tile_tiers(tile: Mapping[str, Any], directory: str) -> list[str]:
    """The tiers of a tile. SR is listed once it exists or its model input does, so that it can be made."""
    candidates = (tile.get("lr_file"), _sr_file(tile))
    has_sr = any(isinstance(name, str) and os.path.isfile(os.path.join(directory, name))
                 for name in candidates)
    return ["lr", *(["sr"] if has_sr else []), "jwst", "jwst_blur"]


def _meta(params: Params) -> dict[str, Any]:
    manifest, directory = _field_manifest(params)
    tiles = manifest.get("tiles")
    if not isinstance(tiles, list) or not tiles:
        raise ViewerError(404, "NEXUS tiled field has no covered Euclid tiles")
    jwst_unit = _jwst_unit(tiles)
    identifier = str(manifest.get("field_id") or "nexus")
    return {
        "count": len(tiles),
        "tiers": [
            {"key": "lr", "label": "LR · Euclid · 255 px", "unit": "e-"},
            {"key": "sr", "label": "SR", "unit": "e-"},
            {"key": "jwst", "label": f"NEXUS {_filter(manifest)} (native)", "unit": jwst_unit},
            {"key": "jwst_blur", "label": "JWST · Gaussian blur · FWHM 1 SR px", "unit": jwst_unit},
        ],
        "default_tier": "lr",
        "band_names": list(BAND_NAMES),
        "color_label": "Euclid colour",
        "missing_tier_labels": {"sr": "Generate SR"},
        "transfer_groups": ["euclid", "jwst"],
        "objects": [{
            "id": f"{identifier}/{int(tile.get('index', index)):04d}",
            **manifest_position(tile),
            "label": f"{index} · RA {float(tile.get('ra_deg', 0.0)):.5f}, "
                     f"Dec {float(tile.get('dec_deg', 0.0)):.5f}",
            "tiers": _tile_tiers(tile, directory),
            "jwst_bands": [_filter(manifest)],
        } for index, tile in enumerate(tiles) if isinstance(tile, Mapping)],
    }


def _lr_cube(directory: str, lr_file: object) -> Served:
    cube, header = read_cube_and_header(product_path(directory, lr_file))
    bands = list(BAND_NAMES[:cube.shape[-1]])
    return cube, {
        "label": "LR · Euclid VIS+Y+J+H · matched 255 × 255 tile" if len(bands) == len(BAND_NAMES)
        else "Euclid VIS · matched 255 × 255 tile",
        "asinh": ASINH_KNEE_E,
        "pixscale": LR_PIXEL_SCALE,
        # In electrons, as the LR of every other tile, so the viewer's own scale fits: no display scale.
        "bands": bands,
        "transfer_group": "euclid",
        "unit": "e-",
        "wcs": celestial_wcs_keywords(header),
    }


def _jwst_cube(manifest: Mapping[str, Any], tile: Mapping[str, Any], directory: str) -> Served:
    cube, header = read_cube_and_header(product_path(directory, tile.get("jwst_file")))
    return cube, {
        "label": f"NEXUS native · {_filter(manifest)}",
        "asinh": 100.0,
        "pixscale": jwst_pixel_scale(tile.get("jwst_metadata"), header),
        "bands": [_filter(manifest)],
        "display_scale": robust_display_scale(cube),
        "transfer_group": "jwst",
        "unit": unit_from_header(header, default=_jwst_unit([tile])),
        "wcs": celestial_wcs_keywords(header),
    }


def _cube(index: int, tier: str, params: Params) -> Served:
    manifest, directory = _field_manifest(params)
    tiles = manifest.get("tiles")
    tile = item_at(tiles if isinstance(tiles, list) else [], index, "NEXUS tiled field index out of range")
    if not isinstance(tile, Mapping):
        raise ViewerError(404, "NEXUS tile is invalid")
    lr_file = tile.get("lr_file") or tile.get("euclid_file")
    inference = _part(tile, "inference")
    sr_pixel_scale = float(inference.get("pixel_scale_arcsec") or SR_PIXEL_SCALE)
    if tier == "lr":
        return _lr_cube(directory, lr_file)
    if tier == "sr":
        sr_file = _sr_file(tile)
        if sr_file is None:
            raise ViewerError(404, "The starfull inference is not available for this NEXUS tile")
        cube, _header = read_cube_and_header(product_path(directory, sr_file))
        return cube, {
            "label": plain_label(str(inference.get("combiner_label") or "SR")),
            "asinh": ASINH_KNEE_E,
            "pixscale": sr_pixel_scale,
            "bands": list(BAND_NAMES[:cube.shape[-1]]),
            "transfer_group": "euclid",
            "unit": "e-",
            "wcs": scaled_wcs_keywords(lr_wcs(directory, lr_file), 2),
        }
    if tier not in {"jwst", "jwst_blur"}:
        raise ViewerError(400, "bad NEXUS tiled-field tier")
    served = _jwst_cube(manifest, tile, directory)
    return blur_to_sr_pixel(served, sr_pixel_scale) if tier == "jwst_blur" else served


COLLECTION = Collection("nexus-field", _meta, _cube, real_sky=True, saved_params=frozenset({"field"}))
