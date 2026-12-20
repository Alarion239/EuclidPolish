"""``jwst-euclid``: saved JWST × Euclid pairs, each image on its own pixel grid.

``?jwst_band=`` selects what the JWST tiers show: one filter by its name, all filters as one color image (the
default, ``colour``) or the filters of a temperature color (``temperature``).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

from euclid_polish.eval.jwst_fields import registration
from euclid_polish.eval.real_tiles import pairs
from euclid_polish.image.wcs_keywords import celestial_wcs_keywords, scaled_wcs_keywords
from euclid_polish.web.viewer.collection import Collection, Params, Served, ViewerError, item_at
from euclid_polish.web.viewer.display import (
    ASINH_KNEE_E,
    BAND_NAMES,
    LR_PIXEL_SCALE,
    SR_PIXEL_SCALE,
    as_hwc,
    plain_label,
    robust_display_scale,
)
from euclid_polish.web.viewer.headers import unit_from_header, unit_of_file
from euclid_polish.web.viewer.saved_images import (
    FIELD_ID,
    approximate_color_band,
    blur_to_sr_pixel,
    filter_wavelength_um,
    lr_wcs,
    manifest_position,
    product_path,
    read_cube_and_header,
    read_sky_image,
    recorded_pixel_scale,
)

_NOT_A_FILTER = {"CLEAR", "N/A", "NONE", "UNKNOWN"}


def _saved_pairs() -> list[tuple[dict[str, Any], str]]:
    """``(manifest, folder)`` of every saved pair, in the order of the page."""
    root = pairs.pair_root()
    found = [(manifest, str(root / str(manifest.get("field_id")))) for manifest in pairs.saved_pairs()
             if FIELD_ID.fullmatch(str(manifest.get("field_id") or ""))]
    if not found:
        raise ViewerError(404, "no saved JWST × Euclid fields")
    return found


# ------------------------------------------------------------------ the filters of a pair

def _main_filter(manifest: Mapping[str, Any]) -> str:
    """The filter of a pair that was saved with one JWST image. NIRCam records some filters as the pupil."""
    metadata = manifest.get("jwst_metadata") or {}
    for candidate in (metadata.get("filter"), metadata.get("pupil"), manifest.get("jwst_filters")):
        name = str(candidate or "").strip().upper()
        if name and name not in _NOT_A_FILTER:
            return name
    return "JWST"


def _filter_entries(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The JWST images of a pair. A pair saved with a single image has no list of them in its manifest."""
    entries = manifest.get("jwst_bands")
    if isinstance(entries, list) and entries:
        return [dict(entry) for entry in entries if isinstance(entry, dict)]
    return [{
        "key": "jwst0",
        "filter": _main_filter(manifest),
        "file": (manifest.get("files") or {}).get("jwst_native"),
        "metadata": manifest.get("jwst_metadata", {}),
        "native_is_field_cutout": bool(manifest.get("jwst_native_is_field_cutout")),
    }]


def _filter_name(entry: Mapping[str, Any]) -> str:
    return str(entry.get("filter") or "").strip().upper()


def _native_image(manifest: Mapping[str, Any], directory: str,
                  entry: Mapping[str, Any]) -> tuple[np.ndarray, WCS]:
    """A JWST image on its own pixel grid; a saved full mosaic is cropped to the field."""
    data, wcs = read_sky_image(product_path(directory, entry.get("file")))
    if entry.get("native_is_field_cutout"):
        return data, wcs
    try:
        center = SkyCoord(ra=float(manifest["ra_deg"]), dec=float(manifest["dec_deg"]),
                          unit="deg", frame="icrs")
        return registration.native_sky_cutout(data, wcs, center, float(manifest["size_arcsec"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ViewerError(404, "legacy JWST product has no usable field geometry") from exc


# ------------------------------------------------------------------ all filters on one grid

@dataclass(frozen=True)
class _AlignedFilters:
    """The JWST images of a pair on the grid of the one with the smallest pixels."""

    entries: list[dict[str, Any]]
    planes: list[np.ndarray]
    grid_filter: str
    #: Pixel scale (arcsec) of the grid, 0 when no image has one on record.
    pixel_scale: float
    wcs: WCS | None


def _aligned_filters(manifest: Mapping[str, Any], directory: str) -> _AlignedFilters:
    loaded: list[tuple[dict[str, Any], np.ndarray, WCS]] = []
    for entry in _filter_entries(manifest):
        try:
            loaded.append((entry, *_native_image(manifest, directory, entry)))
        except ViewerError:
            continue
    if not loaded:
        raise ViewerError(404, "saved field has no usable JWST images")
    scales = [recorded_pixel_scale(entry.get("metadata")) for entry, _data, _wcs in loaded]
    finest = min(range(len(loaded)), key=lambda index: scales[index] or math.inf)
    grid_entry, grid_data, grid_wcs = loaded[finest]
    entries, planes = [], []
    for entry, data, wcs in loaded:
        try:
            plane = (data if wcs is grid_wcs
                     else registration.align_to_target(data, wcs, grid_wcs, grid_data.shape))
        except Exception:  # noqa: BLE001 - a camera that does not overlap leaves the others to show
            continue
        if np.any(np.isfinite(plane)):
            entries.append(entry)
            planes.append(np.asarray(plane, np.float32))
    if not planes:
        raise ViewerError(404, "JWST cameras do not overlap on this field")
    return _AlignedFilters(entries, planes, grid_filter=str(grid_entry.get("filter") or "JWST"),
                           pixel_scale=scales[finest] or 0.0, wcs=grid_wcs)


def _color_channels(entries: list[dict[str, Any]]) -> tuple[list[int], list[int], list[int]]:
    """Which images make the blue, the green and the red light: all of them in three groups by wavelength."""
    ordered = sorted(range(len(entries)), key=lambda index: filter_wavelength_um(entries[index]))
    if len(ordered) == 1:
        return ordered, ordered, ordered
    if len(ordered) == 2:
        return [ordered[0]], [ordered[0]], [ordered[1]]
    blue, green, red = (list(chunk) for chunk in np.array_split(np.asarray(ordered), 3))
    return blue, green, red


def _median_plane(planes: list[np.ndarray]) -> np.ndarray:
    """The median of some planes, 0 where none of them has a value."""
    with warnings.catch_warnings():
        # A pixel outside every camera is empty in all planes, which is expected at the edges.
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(np.stack(planes, axis=0), axis=0)
    return np.nan_to_num(median, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _color_cube(manifest: Mapping[str, Any], directory: str) -> Served:
    """All filters as one RGB image, for display only.

    The surface brightnesses are combined as they are and one stretch is applied to the whole cube, so the
    ratios between the filters stay visible.
    """
    aligned = _aligned_filters(manifest, directory)
    blue, green, red = _color_channels(aligned.entries)
    cube = np.stack([_median_plane([aligned.planes[index] for index in group])
                     for group in (red, green, blue)], axis=-1)

    def names(group: list[int]) -> str:
        return "+".join(str(aligned.entries[index].get("filter") or "JWST") for index in group)

    return cube, {
        "label": f"JWST colour | R {names(red)} | G {names(green)} | B {names(blue)} | "
                 f"display WCS {aligned.grid_filter}",
        "asinh": 0.05,
        "pixscale": aligned.pixel_scale,
        "bands": ["JWST-R", "JWST-G", "JWST-B"],
        "direct_rgb": True,
        "display_scale": robust_display_scale(cube),
        "transfer_group": "jwst",
        "unit": "arb",
        "wcs": celestial_wcs_keywords(aligned.wcs),
    }


def _temperature_cube(manifest: Mapping[str, Any], directory: str) -> Served:
    """The named filters as the channels of one cube, for the temperature colors of the viewer."""
    aligned = _aligned_filters(manifest, directory)
    named = [(band[0], plane) for entry, plane in zip(aligned.entries, aligned.planes, strict=True)
             if (band := approximate_color_band(entry)) is not None]
    if len(named) < 2:
        raise ViewerError(404, "JWST temperature colour needs at least two named filters")
    names = [name for name, _plane in named]
    cube = np.stack([np.nan_to_num(plane, nan=0.0, posinf=0.0, neginf=0.0) for _name, plane in named],
                    axis=-1).astype(np.float32)
    return cube, {
        "label": f"JWST temperature · approximate F### pivots ({'+'.join(names)}) | "
                 f"display WCS {aligned.grid_filter}",
        "asinh": 100.0,
        "pixscale": aligned.pixel_scale,
        "bands": names,
        "display_scale": robust_display_scale(cube),
        "transfer_group": "jwst",
        "unit": "arb",
        "wcs": celestial_wcs_keywords(aligned.wcs),
    }


def _filter_cube(manifest: Mapping[str, Any], directory: str, name: str) -> Served:
    """One JWST filter on its own pixel grid."""
    entry = next((entry for entry in _filter_entries(manifest) if _filter_name(entry) == name), None)
    if entry is None:
        raise ViewerError(404, f"JWST band {name} is unavailable for this field")
    data, wcs = _native_image(manifest, directory, entry)
    metadata = entry.get("metadata") or {}
    return as_hwc(data), {
        "label": f"JWST native · {name} · display-normalised only",
        "asinh": 100.0,
        "pixscale": recorded_pixel_scale(metadata) or 0.0,
        "bands": [name],
        "display_scale": robust_display_scale(data),
        "transfer_group": "jwst",
        "unit": unit_of_file(product_path(directory, entry.get("file")),
                             default=str(metadata.get("units") or "arb")),
        "wcs": celestial_wcs_keywords(wcs),
    }


# ------------------------------------------------------------------ the collection

_TIERS = [
    {"key": "lr", "label": "LR · Euclid VIS"},
    {"key": "sr", "label": "SR", "unit": "e-"},
    {"key": "jwst", "label": "JWST"},
    {"key": "jwst_blur", "label": "JWST · Gaussian blur · FWHM 1 SR px"},
]


def _band_options(filters: list[str]) -> list[dict[str, str]]:
    """The values of ``?jwst_band=`` that some saved pair can show."""
    options = [{"value": "colour", "label": "JWST colour"}]
    if len(filters) >= 2:
        options.append({"value": "temperature", "label": "JWST temperature · approximate"})
    return options + [{"value": name, "label": name} for name in filters]


def _pair_bands(entries: list[dict[str, Any]]) -> list[str]:
    """The values of ``?jwst_band=`` that one pair can show."""
    temperature = ["temperature"] if len(entries) >= 2 else []
    return ["colour", *temperature, *(name for entry in entries if (name := _filter_name(entry)))]


def _meta(_params: Params) -> dict[str, Any]:
    saved = _saved_pairs()
    entries = sorted((entry for manifest, _directory in saved for entry in _filter_entries(manifest)),
                     key=filter_wavelength_um)
    filters = list(dict.fromkeys(name for entry in entries if (name := _filter_name(entry))))
    return {
        "count": len(saved),
        "tiers": [dict(tier) for tier in _TIERS],
        "default_tier": "lr",
        "band_names": list(BAND_NAMES),
        "color_label": "Euclid colour",
        "jwst_band_options": _band_options(filters),
        "extra_color_bands": dict(band for entry in entries
                                  if (band := approximate_color_band(entry)) is not None),
        "missing_tier_labels": {"sr": "Generate SR"},
        "transfer_groups": ["euclid", "jwst"],
        "objects": [{
            "id": str(manifest.get("field_id") or index),
            **manifest_position(manifest),
            "label": f"{index} · {manifest.get('target_name') or 'paired field'}",
            # SR is listed for every pair: where it is missing, the viewer offers to make it.
            "tiers": [tier["key"] for tier in _TIERS],
            "jwst_bands": _pair_bands(_filter_entries(manifest)),
        } for index, (manifest, _directory) in enumerate(saved)],
    }


def _jwst_cube(manifest: Mapping[str, Any], directory: str, choice: str) -> Served:
    if choice in {"", "COLOUR"}:
        return _color_cube(manifest, directory)
    if choice == "TEMPERATURE":
        return _temperature_cube(manifest, directory)
    return _filter_cube(manifest, directory, choice)


def _cube(index: int, tier: str, params: Params) -> Served:
    manifest, directory = item_at(_saved_pairs(), index, "paired field index out of range")
    inference = manifest.get("inference")
    inference = inference if isinstance(inference, dict) else {}
    model_files = inference.get("files") or {}
    lr_file = model_files.get("lr") or (manifest.get("files") or {}).get("euclid")
    sr_pixel_scale = float(inference.get("pixel_scale_arcsec") or SR_PIXEL_SCALE)
    if tier == "lr":
        cube, header = read_cube_and_header(product_path(directory, lr_file))
        return cube, {
            "label": "LR · Euclid VIS",
            "asinh": ASINH_KNEE_E,
            "pixscale": LR_PIXEL_SCALE,
            "bands": list(BAND_NAMES[:cube.shape[-1]]),
            "display_scale": robust_display_scale(cube),
            "transfer_group": "euclid",
            # The input of the model is in electrons; the archive image is in its own unit.
            "unit": unit_from_header(header, default="e-" if model_files.get("lr") else "arb"),
            "wcs": celestial_wcs_keywords(header),
        }
    if tier == "sr":
        if not model_files.get("starfull"):
            raise ViewerError(404, "The starfull inference is not available for this field")
        cube, _header = read_cube_and_header(product_path(directory, model_files["starfull"]))
        return cube, {
            "label": plain_label(str(inference.get("combiner_label") or "SR")),
            "asinh": ASINH_KNEE_E,
            "pixscale": sr_pixel_scale,
            "bands": list(BAND_NAMES[:cube.shape[-1]]),
            "display_scale": robust_display_scale(cube),
            "transfer_group": "euclid",
            "unit": "e-",
            "wcs": scaled_wcs_keywords(lr_wcs(directory, lr_file), 2),
        }
    if tier not in {"jwst", "jwst_blur"}:
        raise ViewerError(400, "bad paired-field tier")
    served = _jwst_cube(manifest, directory, str(params.get("jwst_band") or "colour").strip().upper())
    return blur_to_sr_pixel(served, sr_pixel_scale) if tier == "jwst_blur" else served


COLLECTION = Collection("jwst-euclid", _meta, _cube)
