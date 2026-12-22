"""Saving a crop of the viewer.

Every selected tier is read again through the viewer's collection and cropped to the same square of sky. Its
raw numbers go to a FITS file, and the manifest records where they come from. The folder gets its name from a
hash of its content, so saving the same crop twice gives the same result; it is written under another name
first, so a result on disk is always complete.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.io.checksums import file_sha256
from euclid_polish_lab.web.helpers import viewer_data
from euclid_polish_lab.web.saved_results.bundles import (
    SCHEMA_VERSION,
    ViewerResultError,
    load_manifest,
    results_root,
    write_json,
)
from euclid_polish_lab.web.saved_results.crops import WCS_KEYS, Bounds, SourceTier, clean_wcs, matched_bounds
from euclid_polish_lab.web.saved_results.panels import ASINH_KNEE_E, ASINH_WHITE_E
from euclid_polish_lab.web.saved_results.recipes import JWST_F200W_LABEL
from euclid_polish_lab.web.saved_results.request import (
    Selection,
    crop_selection,
    display_settings,
    finite_number,
    object_index,
    request_payload,
    viewer_params,
)
from euclid_polish_lab.web.saved_results.summary import result_summary

_BAND_NAME = re.compile(r"^[A-Za-z0-9_+-]{1,40}$")
#: The name of a tier in a saved result, by its key in the viewer. ``m:<model>`` is an SR as well; a second
#: SR is ``sr2``, a third ``sr3``.
_LOGICAL_TIERS = {
    "dirty": "dirty",
    "lr": "dirty",
    "real": "dirty",
    "original": "dirty",
    "original_stack": "dirty",
    "sr": "sr",
    "hr": "hr",
    "jwst": "jwst",
}


def _logical_tier(key: str) -> str | None:
    if key.startswith("m:") and len(key) > 2:
        return "sr"
    return _LOGICAL_TIERS.get(key)


# ------------------------------------------------------------------ the tiers of the object

def _viewer_object(meta: Mapping[str, Any], index: int) -> Mapping[str, Any]:
    """The object as the collection lists it, empty when it lists none."""
    objects = meta.get("objects")
    if isinstance(objects, list) and index < len(objects) and isinstance(objects[index], Mapping):
        return objects[index]
    return {}


def _resolve_tiers(meta: Mapping[str, Any], index: int, requested: Sequence[str]) -> list[tuple[str, str]]:
    """``(key in the viewer, name in the result)`` of the requested tiers. Keys match whatever their case."""
    tiers = {str(tier["key"]): tier for tier in meta.get("tiers", [])
             if isinstance(tier, Mapping) and tier.get("key") is not None}
    by_lower_case: dict[str, str] = {}
    for key in tiers:
        by_lower_case.setdefault(key.lower(), key)
    listed = _viewer_object(meta, index).get("tiers")
    available = {str(key).lower() for key in listed} if isinstance(listed, list) else None
    resolved: dict[str, str] = {}
    for raw in requested:
        key = raw if raw in tiers else by_lower_case.get(raw.lower())
        if key is None:
            raise ViewerResultError(400, f"tier {raw} is not advertised by this collection")
        if key.lower() in {seen.lower() for seen in resolved}:
            raise ViewerResultError(400, "duplicate tiers are not allowed")
        logical = _logical_tier(key.lower())
        if logical is None:
            raise ViewerResultError(400, f"tier {key} has no publication-result alias")
        if logical in resolved.values():
            if logical != "sr":
                raise ViewerResultError(400, f"multiple tiers resolve to logical tier {logical}")
            logical = f"sr{sum(name.startswith('sr') for name in resolved.values()) + 1}"
        if tiers[key].get("disabled"):
            raise ViewerResultError(400, f"tier {key} is disabled")
        if available is not None and key.lower() not in available:
            raise ViewerResultError(404, f"tier {key} is unavailable for this object")
        resolved[key] = logical
    return list(resolved.items())


def _bands(info: Mapping[str, Any], meta: Mapping[str, Any], channels: int) -> list[str]:
    raw = info.get("bands") or list(meta.get("band_names", []))[:channels]
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != channels:
        raise ViewerResultError(415, "cube band metadata does not match its channel count")
    bands = [str(item) for item in raw]
    if not all(_BAND_NAME.fullmatch(band) for band in bands) or len(set(bands)) != channels:
        raise ViewerResultError(415, "cube band metadata is invalid")
    return bands


def _load_tier(collection: str, index: int, key: str, logical: str, params: dict[str, str],
               meta: Mapping[str, Any]) -> SourceTier:
    try:
        raw, info = viewer_data.get_cube(collection, index, key, params)
    except viewer_data.ViewerError as exc:
        raise ViewerResultError(exc.code, str(exc)) from exc
    cube = np.ascontiguousarray(raw, dtype=np.float32)
    if cube.ndim != 3 or cube.shape[-1] < 1:
        raise ViewerResultError(415, f"tier {key} did not return an HWC cube")
    pixel_scale = finite_number(info.get("pixscale"), f"tier {key} pixel scale")
    if pixel_scale <= 0.0:
        raise ViewerResultError(415, f"tier {key} has no positive pixel scale")
    display_scale = info.get("display_scale")
    if display_scale is not None:
        display_scale = finite_number(display_scale, f"tier {key} display scale")
        if display_scale <= 0.0:
            raise ViewerResultError(415, f"tier {key} has an invalid display scale")
    bands = _bands(info, meta, cube.shape[-1])
    label = str(info.get("label") or key)
    if logical == "jwst" and len(bands) > 1 and "F200W" in bands and not info.get("direct_rgb"):
        # A NEXUS tile's cube holds every filter on the F200W grid: its F200W plane is the native one.
        cube, bands = np.ascontiguousarray(cube[..., bands.index("F200W"), None]), ["F200W"]
        label = JWST_F200W_LABEL
    return SourceTier(
        source_tier=key,
        logical=logical,
        cube=cube,
        bands=bands,
        pixel_scale=pixel_scale,
        label=label,
        asinh=float(info.get("asinh", ASINH_KNEE_E)),
        display_scale=display_scale,
        direct_rgb=bool(info.get("direct_rgb")),
        transfer_group=str(info.get("transfer_group") or "default"),
        wcs=clean_wcs(info.get("wcs")),
        model_spec=str(info["made_by"]) if info.get("made_by") else None,
    )


def _require_f200w(tiers: Sequence[SourceTier]) -> None:
    """Figures label the JWST image "JWST F200W", so only that filter can be saved as one."""
    for tier in tiers:
        if tier.logical == "jwst" and (tier.bands != ["F200W"] or tier.direct_rgb):
            raise ViewerResultError(
                422,
                "JWST publication results require an exact native F200W plane; "
                "derived color, temperature, and other filters cannot be labeled JWST F200W",
            )


def _source_object(meta: Mapping[str, Any], index: int) -> dict[str, Any] | None:
    """What the manifest keeps about the object, enough to open it in the viewer again."""
    obj = _viewer_object(meta, index)
    if not obj:
        return None
    kept: dict[str, Any] = {key: obj.get(key) for key in ("label", "grade", "subdir")
                            if obj.get(key) is None or isinstance(obj[key], (str, int, float, bool))}
    for key in ("id", "ref", "field"):
        value = obj.get(key)
        if isinstance(value, str) and 0 < len(value) <= 256:
            kept[key] = value
    for key in ("ra", "dec"):
        value = obj.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            kept[key] = float(value)
    if isinstance(obj.get("tiers"), list):
        kept["tiers"] = [str(key) for key in obj["tiers"]]
    return kept


# ------------------------------------------------------------------ the files of a result

def _write_fits(path: Path, cube: np.ndarray, tier: SourceTier, wcs: Mapping[str, Any] | None) -> None:
    """Write a crop with the band on axis 3, and with the WCS of the crop when the tier has one."""
    hdu = fits.PrimaryHDU(data=np.moveaxis(cube, -1, 0))
    hdu.header["LOGTIER"] = (tier.logical[:68], "Stable viewer-result tier alias")
    hdu.header["SRCTIER"] = (tier.source_tier[:68], "Source viewer tier key")
    hdu.header["PIXSCALE"] = (tier.pixel_scale, "arcsec / pixel")
    if wcs:
        for key in WCS_KEYS:
            hdu.header[key] = wcs[key]
        hdu.header["WCSKEEP"] = (True, "Celestial WCS of this crop (CRPIX shifted)")
    else:
        hdu.header["WCSKEEP"] = (False, "Source WCS was not available through viewer API")
    hdu.header["DSPAPPL"] = (False, "Display transfer has not been applied")
    for index, band in enumerate(tier.bands):
        hdu.header[f"BAND{index}"] = (band, "Channel name")
    # By default astropy writes the time into the comments of the checksums. The name of a result is a hash
    # of these bytes, so the same crop saved a second later would get another name.
    hdu.add_datasum(when="data unit checksum")
    hdu.add_checksum(when="HDU checksum", override_datasum=True)
    hdu.writeto(path, overwrite=False)


def _save_tier(folder: Path, tier: SourceTier, bounds: Bounds) -> dict[str, Any]:
    """Write the crop of one tier; returns its manifest entry."""
    crop = bounds.crop(tier.cube)
    wcs = bounds.wcs(tier.wcs)
    path = folder / f"{tier.logical}.fits"
    _write_fits(path, crop, tier, wcs)
    return {
        "filename": path.name,
        "sha256": file_sha256(path),
        "shape_hwc": list(crop.shape),
        "dtype": "float32",
        "bands": tier.bands,
        "pixscale_arcsec": tier.pixel_scale,
        "source_tier": tier.source_tier,
        "source_label": tier.label,
        "source_asinh": tier.asinh,
        "display_scale": tier.display_scale,
        "direct_rgb": tier.direct_rgb,
        "transfer_group": tier.transfer_group,
        "wcs": wcs is not None,
        # Which model made a ``production`` SR: the spec alone would name whatever is production later.
        **({"model_spec": tier.model_spec} if tier.model_spec else {}),
    }


def _manifest(facts: Mapping[str, Any], files: Mapping[str, dict[str, Any]],
              center: dict[str, float] | None) -> dict[str, Any]:
    """The manifest of a result. Its name is a hash of the files and of ``facts`` (source, selection, …)."""
    hashed = ("sha256", "bands", "pixscale_arcsec", "source_tier")
    identity = {
        "schema_version": SCHEMA_VERSION,
        **facts,
        "files": {logical: {key: entry[key] for key in hashed} for logical, entry in files.items()},
    }
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    identity_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    wcs_tiers = [logical for logical, entry in files.items() if entry["wcs"]]
    return {
        "schema_version": SCHEMA_VERSION,
        "complete": True,
        "id": f"vr-{identity_sha256[:24]}",
        "identity_sha256": identity_sha256,
        "created_utc": datetime.now(UTC).isoformat(),
        **facts,
        "bands": {logical: entry["bands"] for logical, entry in files.items()},
        "pixscale_arcsec": {logical: entry["pixscale_arcsec"] for logical, entry in files.items()},
        "logical_tiers": list(files),
        "files": files,
        "rendering": {
            "transfer": "asinh_absolute",
            "knee_e": ASINH_KNEE_E,
            "white_e": ASINH_WHITE_E,
            "vis_h_false_colour": "VIS cyan; H_E amber",
        },
        "wcs_preserved": len(wcs_tiers) == len(files),
        "wcs_tiers": wcs_tiers,
        "center": center,
    }


def _put_in_place(staging: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Give the folder its final name; returns the manifest there: an older one for a crop saved before."""
    final = staging.parent / manifest["id"]
    if not final.exists():
        try:
            os.rename(staging, final)
            return manifest
        except OSError:
            # Another request may have saved the same crop since the check.
            if not final.exists():
                raise
    existing = load_manifest(final, expected_id=manifest["id"], verify_hashes=True)
    if existing is None or existing.get("identity_sha256") != manifest["identity_sha256"]:
        raise ViewerResultError(409, "saved-result identifier collision")
    return existing


def _publish(tiers: Sequence[SourceTier], selection: Selection, source: dict[str, Any],
             display: dict[str, Any]) -> dict[str, Any]:
    """Write the files of a result; returns its manifest."""
    bounds, center = matched_bounds(tiers, selection)
    facts = {
        "source": source,
        "selection": selection.to_dict(),
        "bounds": {tier.logical: bound.to_dict() for tier, bound in zip(tiers, bounds, strict=True)},
        "display": display,
    }
    root = results_root()
    try:
        root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    except OSError as exc:
        raise ViewerResultError(500, "could not create the viewer-results store") from exc
    try:
        files = {tier.logical: _save_tier(staging, tier, bound)
                 for tier, bound in zip(tiers, bounds, strict=True)}
        manifest = _manifest(facts, files, center)
        write_json(staging / "manifest.json", manifest)
        return _put_in_place(staging, manifest)
    except ViewerResultError:
        raise
    except Exception as exc:
        raise ViewerResultError(500, "could not save the viewer result") from exc
    finally:
        # Nothing is left here once the folder has its final name.
        shutil.rmtree(staging, ignore_errors=True)


# ------------------------------------------------------------------ the request

def _collection_name(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9-]{1,64}", value):
        raise ViewerResultError(400, "collection is invalid")
    return value


def save_result(raw_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Save the crop that a request describes; returns the summary of the result."""
    payload = request_payload(raw_payload)
    name = _collection_name(payload.get("collection"))
    index = object_index(payload.get("index"))
    collection = viewer_data.COLLECTIONS.get(name)
    if collection is None or collection.saved_params is None:
        raise ViewerResultError(404, "unknown viewer collection")
    params = viewer_params(payload["params"], collection.saved_params)
    selection = crop_selection(payload["selection"])
    display = display_settings(payload["display"])
    try:
        meta = viewer_data.get_meta(name, params)
    except viewer_data.ViewerError as exc:
        raise ViewerResultError(exc.code, str(exc)) from exc
    count = meta.get("count")
    if not isinstance(count, int) or index >= count:
        raise ViewerResultError(404, "viewer object index is unavailable")
    resolved = _resolve_tiers(meta, index, payload["tiers"])
    if (collection.shows_jwst_in_color and "jwst" in dict(resolved).values()
            and params.get("jwst_band", "").upper() != "F200W"):
        raise ViewerResultError(
            422,
            "JWST publication results require explicit native F200W; "
            "select F200W instead of the derived/default color or temperature view",
        )
    tiers = [_load_tier(name, index, key, logical, params, meta) for key, logical in resolved]
    _require_f200w(tiers)
    source = {
        "collection": name,
        "regime": "real" if collection.real_sky else "synthetic",
        "index": index,
        "params": params,
        "object": _source_object(meta, index),
        "viewer_tiers": [tier.source_tier for tier in tiers],
    }
    return result_summary(_publish(tiers, selection, source, display))
