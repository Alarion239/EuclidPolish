"""``jwst-euclid``: saved JWST × Euclid pairs, each image on its own pixel grid."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord

from euclid_polish.config import Config
from euclid_polish.eval.jwst_fields import registration
from euclid_polish.eval.real_tiles import (
    pairs,
)
from euclid_polish.image.wcs_keywords import celestial_wcs_keywords, scaled_wcs_keywords
from euclid_polish.web.viewer.collection import Collection, ViewerError
from euclid_polish.web.viewer.display import BAND_NAMES, as_hwc, plain_label, robust_display_scale
from euclid_polish.web.viewer.headers import image_unit, unit_from_header
from euclid_polish.web.viewer.saved_images import (
    FIELD_ID,
    approximate_color_band,
    blur_to_sr_pixel,
    filter_wavelength_um,
    lr_wcs,
    manifest_position,
    product_path,
    read_cube,
    read_cube_and_header,
    read_sky_image,
)


def _band_name(manifest: dict[str, Any]) -> str:
    """Return the real JWST filter/pupil name, excluding non-band CLEAR."""
    metadata = manifest.get("jwst_metadata", {}) or {}
    candidates = (
        metadata.get("filter"),
        metadata.get("pupil"),
        manifest.get("jwst_filters"),
    )
    for candidate in candidates:
        text = str(candidate or "").strip().upper()
        if text and text not in {"CLEAR", "N/A", "NONE", "UNKNOWN"}:
            return text
    return "JWST"


def _band_entries(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalise old one-product manifests and current multi-filter locations."""
    entries = manifest.get("jwst_bands", [])
    if isinstance(entries, list) and entries:
        return [dict(entry) for entry in entries if isinstance(entry, dict)]
    files = manifest.get("files", {}) or {}
    return [{
        "key": "jwst0",
        "filter": _band_name(manifest),
        "file": files.get("jwst_native"),
        "metadata": manifest.get("jwst_metadata", {}),
        "native_is_field_cutout": bool(manifest.get("jwst_native_is_field_cutout")),
    }]


def _native_image(
    manifest: dict[str, Any], directory: str, entry: dict[str, Any],
) -> tuple[np.ndarray, Any]:
    """Return JWST at its source pixel scale, cropping legacy full products only."""
    data, _header, wcs = read_sky_image(product_path(directory, entry.get("file")))
    if entry.get("native_is_field_cutout"):
        return data, wcs
    try:
        coordinate = SkyCoord(
            ra=float(manifest["ra_deg"]), dec=float(manifest["dec_deg"]), unit="deg", frame="icrs",
        )
        return registration.native_sky_cutout(
            data, wcs, coordinate, float(manifest["size_arcsec"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ViewerError(404, "legacy JWST product has no usable field geometry") from exc


def _saved_pairs() -> list[tuple[dict[str, Any], str]]:
    """Return saved paired fields in the stable location-carousel order."""
    found: list[tuple[dict[str, Any], str]] = []
    for manifest in pairs.saved_pairs():
        identifier = str(manifest.get("field_id") or "")
        if not FIELD_ID.fullmatch(identifier):
            continue
        directory = pairs.pair_root() / identifier
        found.append((manifest, str(directory)))
    if not found:
        raise ViewerError(404, "no saved JWST × Euclid fields")
    return found


def _color_channel_groups(entries: list[dict[str, Any]]) -> tuple[list[int], list[int], list[int]]:
    """Assign every available filter to blue, green, or red display light."""
    ordered = sorted(range(len(entries)), key=lambda index: filter_wavelength_um(entries[index]))
    if len(ordered) == 1:
        return ordered, ordered, ordered
    if len(ordered) == 2:
        return [ordered[0]], [ordered[0]], [ordered[1]]
    blue, green, red = (list(chunk) for chunk in np.array_split(np.asarray(ordered), 3))
    return blue, green, red


def _aligned_planes(
    manifest: dict[str, Any], directory: str,
) -> tuple[list[dict[str, Any]], list[np.ndarray], str, float, Any]:
    """Return the usable JWST planes on the finest native JWST display WCS
    (entries, planes, reference filter, reference pixel scale, reference WCS)."""
    loaded: list[tuple[dict[str, Any], np.ndarray, Any, float]] = []
    for entry in _band_entries(manifest):
        try:
            data, wcs = _native_image(manifest, directory, entry)
        except ViewerError:
            continue
        metadata = entry.get("metadata", {}) or {}
        scales = metadata.get("pixel_scale_arcsec", [])
        scale = float(scales[0]) if isinstance(scales, list) and scales else math.inf
        if not math.isfinite(scale) or scale <= 0:
            scale = math.inf
        loaded.append((entry, np.asarray(data, np.float32), wcs, scale))
    if not loaded:
        raise ViewerError(404, "saved field has no usable JWST images")

    reference_index = min(range(len(loaded)), key=lambda index: loaded[index][3])
    reference_entry, reference_data, reference_wcs, reference_scale = loaded[reference_index]
    aligned_entries: list[dict[str, Any]] = []
    aligned_planes: list[np.ndarray] = []
    for entry, data, wcs, _scale in loaded:
        try:
            plane = data if wcs is reference_wcs else registration.align_to_target(
                data, wcs, reference_wcs, reference_data.shape,
            )
        except Exception:  # noqa: BLE001 - a non-overlapping camera need not break colour
            continue
        if np.any(np.isfinite(plane)):
            aligned_entries.append(entry)
            aligned_planes.append(np.asarray(plane, np.float32))
    if not aligned_planes:
        raise ViewerError(404, "JWST cameras do not overlap on this field")
    reference_filter = str(reference_entry.get("filter") or "JWST")
    return (aligned_entries, aligned_planes, reference_filter, reference_scale,
            reference_wcs)


def _color_cube(manifest: dict[str, Any], directory: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a display-only RGB composite while retaining the source FITS grids.

    Native JWST files remain untouched in the cache.  For the viewer only,
    every usable filter is sampled onto the finest saved JWST WCS, then split
    by wavelength into blue/green/red groups.  The aligned native brightnesses
    are combined directly: one shared display stretch is applied to the final
    cube, so inter-filter brightness ratios remain intact.
    """
    (aligned_entries, aligned_planes, reference_filter, reference_scale,
     reference_wcs) = _aligned_planes(manifest, directory)

    blue_indices, green_indices, red_indices = _color_channel_groups(aligned_entries)

    def channel(indices: list[int]) -> np.ndarray:
        stack = np.stack([aligned_planes[index] for index in indices], axis=0)
        # WCS resampling leaves a NaN rim where a coarser camera has no source
        # pixels.  A fully empty edge is expected and transparent in display.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            plane = np.nanmedian(stack, axis=0)
        return np.nan_to_num(plane, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    blue, green, red = channel(blue_indices), channel(green_indices), channel(red_indices)
    cube = np.stack([red, green, blue], axis=-1)

    def names(indices: list[int]) -> str:
        return "+".join(str(aligned_entries[index].get("filter") or "JWST") for index in indices)

    return cube, {
        "label": (
            f"JWST colour | R {names(red_indices)} | G {names(green_indices)} | "
            f"B {names(blue_indices)} | display WCS {reference_filter}"
        ),
        "asinh": 0.05,
        "pixscale": reference_scale if math.isfinite(reference_scale) else 0.0,
        "bands": ["JWST-R", "JWST-G", "JWST-B"],
        "direct_rgb": True,
        "display_scale": robust_display_scale(cube),
        "transfer_group": "jwst",
        "unit": "arb",                     # display-only colour composite
        "wcs": celestial_wcs_keywords(reference_wcs),
    }


def _temperature_cube(manifest: dict[str, Any], directory: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Build an approximate JWST temperature cube from native brightnesses."""
    (entries, planes, reference_filter, reference_scale,
     reference_wcs) = _aligned_planes(manifest, directory)
    bands_and_meta = [approximate_color_band(entry) for entry in entries]
    usable = [item for item in bands_and_meta if item is not None]
    if len(usable) < 2:
        raise ViewerError(404, "JWST temperature colour needs at least two named filters")
    names = [item[0] for item in usable]
    selected_planes = [
        np.nan_to_num(planes[index], nan=0.0, posinf=0.0, neginf=0.0)
        for index, item in enumerate(bands_and_meta) if item is not None
    ]
    cube = np.stack(selected_planes, axis=-1).astype(np.float32)
    return cube, {
        "label": (
            f"JWST temperature · approximate F### pivots ({'+'.join(names)}) | "
            f"display WCS {reference_filter}"
        ),
        "asinh": 100.0,
        "pixscale": reference_scale if math.isfinite(reference_scale) else 0.0,
        "bands": names,
        "display_scale": robust_display_scale(cube),
        "transfer_group": "jwst",
        "unit": "arb",
        "wcs": celestial_wcs_keywords(reference_wcs),
    }


def _meta(params: dict[str, str]) -> dict[str, Any]:
    saved = _saved_pairs()
    seen_filters: set[str] = set()
    jwst_band_options = [{"value": "colour", "label": "JWST colour"}]
    filter_entries = sorted(
        (entry for manifest, _directory in saved for entry in _band_entries(manifest)),
        key=filter_wavelength_um,
    )
    for entry in filter_entries:
        band = str(entry.get("filter") or "").strip().upper()
        if not band or band in seen_filters:
            continue
        seen_filters.add(band)
        jwst_band_options.append({"value": band, "label": band})
    if len(seen_filters) >= 2:
        jwst_band_options.insert(1, {
            "value": "temperature",
            "label": "JWST temperature · approximate",
        })
    jwst_color_bands = dict(
        item for entry in filter_entries if (item := approximate_color_band(entry)) is not None
    )
    tiers = [
        {"key": "lr", "label": "LR · Euclid VIS"},
        {"key": "sr", "label": "SR", "unit": "e-"},
        {"key": "jwst", "label": "JWST"},
        {"key": "jwst_blur", "label": "JWST · Gaussian blur · FWHM 1 SR px"},
    ]
    return {
        "count": len(saved),
        "tiers": tiers,
        "default_tier": "lr",
        "band_names": list(BAND_NAMES),
        "color_label": "Euclid colour",
        "jwst_band_options": jwst_band_options,
        "extra_color_bands": jwst_color_bands,
        "missing_tier_labels": {"sr": "Generate SR"},
        "transfer_groups": ["euclid", "jwst"],
        "objects": [
            {
                "id": str(manifest.get("field_id") or index),
                **manifest_position(manifest),
                "label": f"{index} · {manifest.get('target_name') or 'paired field'}",
                # Keep SR in every comparison row.  Before inference its tile
                # is an explicit "Generate SR" affordance rather than a hidden
                # tier, while after inference the same tile receives the result.
                "tiers": [tier["key"] for tier in tiers],
                "jwst_bands": ["colour"] + (
                    ["temperature"] if len(_band_entries(manifest)) >= 2 else []
                ) + [
                    str(entry.get("filter") or "").strip().upper()
                    for entry in _band_entries(manifest)
                    if str(entry.get("filter") or "").strip()
                ],
            }
            for index, (manifest, _directory) in enumerate(saved)
        ],
    }


def _cube(index: int, tier: str, params: dict[str, str]):
    saved = _saved_pairs()
    if not 0 <= index < len(saved):
        raise ViewerError(404, "paired field index out of range")
    manifest, directory = saved[index]
    files = manifest.get("files", {}) or {}
    inference = manifest.get("inference", {}) or {}
    inference_files = inference.get("files", {}) if isinstance(inference, dict) else {}
    lr_source = inference_files.get("lr") or files.get("euclid")
    if tier == "lr":
        cube, header = read_cube_and_header(product_path(directory, lr_source))
        bands = list(BAND_NAMES[:cube.shape[-1]])
        return cube, {
            "label": "LR · Euclid VIS",
            "asinh": float(Config.STRETCH_SCALE_E),
            "pixscale": float(Config.VIS_PIXEL_SCALE_ARCSEC),
            "bands": bands,
            "display_scale": robust_display_scale(cube),
            "transfer_group": "euclid",
            "unit": unit_from_header(
                header, default="e-" if inference_files.get("lr") else "arb"),
            "wcs": celestial_wcs_keywords(header),
        }
    if tier == "sr":
        source = inference_files.get("starfull")
        if not source:
            raise ViewerError(404, "The starfull inference is not available for this field")
        cube = read_cube(product_path(directory, source))
        bands = list(BAND_NAMES[:cube.shape[-1]])
        return cube, {
            "label": plain_label(str(inference.get("combiner_label") or "SR")),
            "asinh": float(Config.STRETCH_SCALE_E),
            "pixscale": float(inference.get("pixel_scale_arcsec") or Config.DEFAULT_PIXEL_SCALE),
            "bands": bands,
            "display_scale": robust_display_scale(cube),
            "transfer_group": "euclid",
            "unit": "e-",
            # SR grid = the LR grid magnified ×2 (one consistent rule).
            "wcs": scaled_wcs_keywords(
                lr_wcs(directory, lr_source), 2),
        }
    if tier in {"jwst", "jwst_blur"}:
        choice = str(params.get("jwst_band") or "colour").strip().upper()
        if choice in {"", "COLOUR"}:
            result = _color_cube(manifest, directory)
        elif choice == "TEMPERATURE":
            result = _temperature_cube(manifest, directory)
        else:
            entry = next(
                (candidate for candidate in _band_entries(manifest)
                 if str(candidate.get("filter") or "").strip().upper() == choice),
                None,
            )
            if entry is None:
                raise ViewerError(404, f"JWST band {choice} is unavailable for this field")
            data, native_wcs = _native_image(manifest, directory, entry)
            metadata = entry.get("metadata", {}) or {}
            scales = metadata.get("pixel_scale_arcsec", [])
            scale = float(scales[0]) if isinstance(scales, list) and scales else 0.0
            result = as_hwc(data), {
                "label": f"JWST native · {choice} · display-normalised only",
                "asinh": 100.0,
                "pixscale": scale if math.isfinite(scale) else 0.0,
                "bands": [choice],
                "display_scale": robust_display_scale(data),
                "transfer_group": "jwst",
                "unit": image_unit(product_path(directory, entry.get("file")),
                                    default=str(metadata.get("units") or "arb")),
                "wcs": celestial_wcs_keywords(native_wcs),
            }
        if tier == "jwst_blur":
            sr_scale = float(inference.get("pixel_scale_arcsec") or Config.DEFAULT_PIXEL_SCALE)
            return blur_to_sr_pixel(*result, sr_pixel_scale_arcsec=sr_scale)
        return result
    raise ViewerError(400, "bad paired-field tier")


COLLECTION = Collection("jwst-euclid", _meta, _cube)
