"""Saving a crop of the viewer: every selected tier as a FITS file of its raw numbers."""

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

from euclid_polish.image import wcs_keywords
from euclid_polish.web.helpers import viewer_data
from euclid_polish.web.saved_results.bundles import (
    SCHEMA_VERSION,
    ViewerResultError,
    load_manifest,
    results_root,
    sha256,
)
from euclid_polish.web.saved_results.crops import WCS_KEYS, clean_wcs, matched_bounds
from euclid_polish.web.saved_results.panels import ASINH_KNEE_E, ASINH_WHITE_E
from euclid_polish.web.saved_results.request import (
    crop_selection,
    display_settings,
    finite_number,
    request_payload,
    viewer_params,
)
from euclid_polish.web.saved_results.summary import REAL_COLLECTIONS, result_summary

_COLLECTION = re.compile(r"^[A-Za-z0-9-]{1,64}$")
_BAND_NAME = re.compile(r"^[A-Za-z0-9_+-]{1,40}$")
_ALIASES = {
    "dirty": "dirty",
    "lr": "dirty",
    "real": "dirty",
    "original": "dirty",
    "original_stack": "dirty",
    "sr": "sr",
    "hr": "hr",
    "jwst": "jwst",
}


def _logical_alias(tier_key: str) -> str | None:
    """The stable logical tier of a viewer tier key (lower-cased), or None.
    ``m:<spec>`` (the ``real`` collection's model outputs) is the SR panel."""
    if tier_key in _ALIASES:
        return _ALIASES[tier_key]
    if tier_key.startswith("m:") and len(tier_key) > 2:
        return "sr"
    return None



def _source_tiers(meta: Mapping[str, Any], requested: Sequence[str]) -> list[tuple[str, str]]:
    advertised = [tier for tier in meta.get("tiers", []) if isinstance(tier, Mapping)]
    key_map = {str(tier.get("key")): tier for tier in advertised if tier.get("key") is not None}
    lower_map: dict[str, str] = {}
    for key in key_map:
        if key.lower() in lower_map and lower_map[key.lower()] != key:
            continue
        lower_map[key.lower()] = key

    object_tiers: set[str] | None = None
    objects = meta.get("objects")
    index = int(meta.get("_selected_index", -1))
    if isinstance(objects, list) and 0 <= index < len(objects):
        obj = objects[index]
        if isinstance(obj, Mapping) and isinstance(obj.get("tiers"), list):
            object_tiers = {str(item).lower() for item in obj["tiers"]}

    resolved: list[tuple[str, str]] = []
    source_seen: set[str] = set()
    logical_seen: set[str] = set()
    for raw in requested:
        source = raw if raw in key_map else lower_map.get(raw.lower())
        if source is None:
            raise ViewerResultError(400, f"tier {raw} is not advertised by this collection")
        lowered = source.lower()
        if lowered == "morph":
            raise ViewerResultError(400, "the client-animated morph tier cannot be saved")
        if lowered in source_seen:
            raise ViewerResultError(400, "duplicate tiers are not allowed")
        source_seen.add(lowered)
        logical = _logical_alias(lowered)
        if logical is None:
            raise ViewerResultError(400, f"tier {source} has no publication-result alias")
        if logical in logical_seen:
            raise ViewerResultError(400, f"multiple tiers resolve to logical tier {logical}")
        logical_seen.add(logical)
        if bool(key_map[source].get("disabled")):
            raise ViewerResultError(400, f"tier {source} is disabled")
        if object_tiers is not None and lowered not in object_tiers:
            raise ViewerResultError(404, f"tier {source} is unavailable for this object")
        resolved.append((source, logical))
    return resolved



def _bands(info: Mapping[str, Any], meta: Mapping[str, Any], channels: int) -> list[str]:
    raw = info.get("bands") or list(meta.get("band_names", []))[:channels]
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != channels:
        raise ViewerResultError(415, "cube band metadata does not match its channel count")
    bands = [str(item) for item in raw]
    if any(not _BAND_NAME.fullmatch(item) for item in bands) or len(set(bands)) != len(bands):
        raise ViewerResultError(415, "cube band metadata is invalid")
    return bands



def _safe_object(meta: Mapping[str, Any], index: int) -> dict[str, Any] | None:
    objects = meta.get("objects")
    if not isinstance(objects, list) or not 0 <= index < len(objects):
        return None
    obj = objects[index]
    if not isinstance(obj, Mapping):
        return None
    out: dict[str, Any] = {}
    for key in ("label", "grade", "subdir"):
        value = obj.get(key)
        if isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
    # The stable object id (C6) and, for real objects, the sky position and
    # the C9 tile reference — so a saved result can reopen its source.
    for key in ("id", "ref", "field"):
        value = obj.get(key)
        if isinstance(value, str) and value and len(value) <= 256:
            out[key] = value
    for key in ("ra", "dec"):
        value = obj.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            out[key] = float(value)
    if isinstance(obj.get("tiers"), list):
        out["tiers"] = [str(item) for item in obj["tiers"]]
    return out



def _write_fits(
    path: Path,
    cube: np.ndarray,
    *,
    logical: str,
    source_tier: str,
    bands: Sequence[str],
    pixscale: float,
    wcs: Mapping[str, Any] | None = None,
) -> None:
    """``wcs`` = the crop's own celestial WCS keywords (FITS 1-based, axis 1
    = column) or None; axis 3 of the written cube is the band."""
    data = np.moveaxis(np.ascontiguousarray(cube, dtype=np.float32), -1, 0)
    hdu = fits.PrimaryHDU(data=data)
    hdu.header["LOGTIER"] = (logical[:68], "Stable viewer-result tier alias")
    hdu.header["SRCTIER"] = (source_tier[:68], "Source viewer tier key")
    hdu.header["PIXSCALE"] = (float(pixscale), "arcsec / pixel")
    if wcs:
        for key in WCS_KEYS:
            hdu.header[key] = wcs[key]
        hdu.header["WCSKEEP"] = (True, "Celestial WCS of this crop (CRPIX shifted)")
    else:
        hdu.header["WCSKEEP"] = (False, "Source WCS was not available through viewer API")
    hdu.header["DSPAPPL"] = (False, "Display transfer has not been applied")
    for index, band in enumerate(bands):
        hdu.header[f"BAND{index}"] = (str(band), "Channel name")
    # Fixed checksum comments: astropy's default stamps the wall-clock second
    # into them, and the result ID hashes these bytes, so an identical save in
    # a later second would get a new ID instead of being idempotent.
    hdu.add_datasum(when="data unit checksum")
    hdu.add_checksum(when="HDU checksum", override_datasum=True)
    hdu.writeto(path, overwrite=False)



def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()



def _write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())



def _load_cube_for_save(
    collection: str,
    index: int,
    source_tier: str,
    logical: str,
    params: dict[str, str],
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    try:
        cube, info = viewer_data.get_cube(collection, index, source_tier, params)
    except viewer_data.ViewerError as exc:
        raise ViewerResultError(exc.code, str(exc)) from exc
    array = np.asarray(cube, dtype=np.float32)
    if array.ndim != 3 or array.shape[-1] < 1:
        raise ViewerResultError(415, f"tier {source_tier} did not return an HWC cube")
    pixscale = finite_number(info.get("pixscale"), f"tier {source_tier} pixel scale")
    if pixscale <= 0.0:
        raise ViewerResultError(415, f"tier {source_tier} has no positive pixel scale")
    display_scale_raw = info.get("display_scale")
    display_scale = None
    if display_scale_raw is not None:
        candidate = finite_number(display_scale_raw, f"tier {source_tier} display scale")
        if candidate <= 0.0:
            raise ViewerResultError(415, f"tier {source_tier} has an invalid display scale")
        display_scale = candidate
    return {
        "source_tier": source_tier,
        "logical": logical,
        "cube": np.ascontiguousarray(array),
        "bands": _bands(info, meta, array.shape[-1]),
        "pixscale": pixscale,
        "label": str(info.get("label") or source_tier),
        "asinh": float(info.get("asinh", ASINH_KNEE_E)),
        "display_scale": display_scale,
        "direct_rgb": bool(info.get("direct_rgb")),
        "transfer_group": str(info.get("transfer_group") or "default"),
        "wcs": clean_wcs(info.get("wcs")),
    }



def _require_native_f200w_request(
    collection: str,
    params: Mapping[str, str],
    resolved: Sequence[tuple[str, str]],
) -> None:
    """Reject the paired-field viewer's derived default before loading it.

    ``jwst-euclid`` defaults ``jwst_band`` to ``colour`` in the live viewer.
    That is a derived, registered RGB display product, not the native NEXUS
    F200W reference promised by the publication recipe.  Silently replacing
    it here would make the saved provenance disagree with what the user saw.
    """
    if not any(logical == "jwst" for _source, logical in resolved):
        return
    if collection == "jwst-euclid" and str(params.get("jwst_band") or "").upper() != "F200W":
        raise ViewerResultError(
            422,
            "JWST publication results require explicit native F200W; "
            "select F200W instead of the derived/default colour or temperature view",
        )



def _require_loaded_native_f200w(loaded: Sequence[Mapping[str, Any]]) -> None:
    """Verify the source loader actually returned one non-derived F200W plane."""
    for item in loaded:
        if item.get("logical") != "jwst":
            continue
        if item.get("bands") != ["F200W"] or bool(item.get("direct_rgb")):
            raise ViewerResultError(
                422,
                "JWST publication results require an exact native F200W plane; "
                "derived colour, temperature, and other filters cannot be labelled NEXUS F200W",
            )



def save_result(raw_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate, stage, and atomically publish one saved viewer selection."""
    payload = request_payload(raw_payload)
    collection = payload.get("collection")
    if not isinstance(collection, str) or not _COLLECTION.fullmatch(collection):
        raise ViewerResultError(400, "collection is invalid")
    index_raw = payload.get("index")
    if isinstance(index_raw, bool):
        raise ViewerResultError(400, "index must be an integer")
    try:
        index = int(index_raw)
    except (TypeError, ValueError) as exc:
        raise ViewerResultError(400, "index must be an integer") from exc
    if index < 0:
        raise ViewerResultError(400, "index must be non-negative")

    params = viewer_params(collection, payload["params"])
    selection = crop_selection(payload["selection"])
    display = display_settings(payload["display"])
    try:
        meta = viewer_data.get_meta(collection, params)
    except viewer_data.ViewerError as exc:
        raise ViewerResultError(exc.code, str(exc)) from exc
    count = meta.get("count")
    if not isinstance(count, int) or not 0 <= index < count:
        raise ViewerResultError(404, "viewer object index is unavailable")
    meta_for_tiers = dict(meta)
    meta_for_tiers["_selected_index"] = index
    resolved = _source_tiers(meta_for_tiers, payload["tiers"])
    _require_native_f200w_request(collection, params, resolved)
    loaded = [
        _load_cube_for_save(collection, index, source, logical, params, meta)
        for source, logical in resolved
    ]
    _require_loaded_native_f200w(loaded)

    center = matched_bounds(loaded, selection)
    bounds: dict[str, dict[str, Any]] = {item["logical"]: item["bounds"] for item in loaded}

    source = {
        "collection": collection,
        "regime": "real" if collection in REAL_COLLECTIONS else "synthetic",
        "index": index,
        "params": params,
        "object": _safe_object(meta, index),
        "viewer_tiers": [item["source_tier"] for item in loaded],
    }
    root = results_root()
    try:
        root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    except OSError as exc:
        raise ViewerResultError(500, "could not create the viewer-results store") from exc

    published = False
    try:
        files: dict[str, dict[str, Any]] = {}
        for item in loaded:
            logical = item["logical"]
            b = item["bounds"]
            crop = np.ascontiguousarray(
                item["cube"][b["y0"]:b["y1"], b["x0"]:b["x1"], :],
                dtype=np.float32,
            )
            filename = f"{logical}.fits"
            path = staging / filename
            crop_wcs = (wcs_keywords.shifted_wcs_keywords(item["wcs"], dx=b["x0"], dy=b["y0"])
                        if item.get("wcs") else None)
            _write_fits(
                path,
                crop,
                logical=logical,
                source_tier=item["source_tier"],
                bands=item["bands"],
                pixscale=item["pixscale"],
                wcs=crop_wcs,
            )
            files[logical] = {
                "filename": filename,
                "sha256": sha256(path),
                "shape_hwc": list(crop.shape),
                "dtype": "float32",
                "bands": item["bands"],
                "pixscale_arcsec": item["pixscale"],
                "source_tier": item["source_tier"],
                "source_label": item["label"],
                "source_asinh": item["asinh"],
                "display_scale": item["display_scale"],
                "direct_rgb": item["direct_rgb"],
                "transfer_group": item["transfer_group"],
                "wcs": crop_wcs is not None,
            }
        wcs_tiers = [logical for logical, entry in files.items() if entry["wcs"]]

        identity = {
            "schema_version": SCHEMA_VERSION,
            "source": source,
            "selection": selection,
            "bounds": bounds,
            "files": {
                key: {
                    "sha256": value["sha256"],
                    "bands": value["bands"],
                    "pixscale_arcsec": value["pixscale_arcsec"],
                    "source_tier": value["source_tier"],
                }
                for key, value in files.items()
            },
            "display": display,
        }
        identity_sha256 = _canonical_sha256(identity)
        result_id = f"vr-{identity_sha256[:24]}"
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "complete": True,
            "id": result_id,
            "identity_sha256": identity_sha256,
            "created_utc": datetime.now(UTC).isoformat(),
            "source": source,
            "selection": selection,
            "bounds": bounds,
            "bands": {key: value["bands"] for key, value in files.items()},
            "pixscale_arcsec": {
                key: value["pixscale_arcsec"] for key, value in files.items()
            },
            "logical_tiers": list(files),
            "files": files,
            "display": display,
            "rendering": {
                "transfer": "asinh_absolute",
                "knee_e": ASINH_KNEE_E,
                "white_e": ASINH_WHITE_E,
                "vis_h_false_colour": "VIS cyan; H_E amber",
            },
            "wcs_preserved": bool(files) and len(wcs_tiers) == len(files),
            "wcs_tiers": wcs_tiers,
            "center": center,
        }
        _write_manifest(staging / "manifest.json", manifest)

        final = root / result_id
        if final.exists():
            existing = load_manifest(
                final, expected_id=result_id, verify_hashes=True,
            )
            if existing is None or existing.get("identity_sha256") != identity_sha256:
                raise ViewerResultError(409, "saved-result identifier collision")
            return result_summary(existing)
        try:
            os.rename(staging, final)
        except FileExistsError:
            existing = load_manifest(
                final, expected_id=result_id, verify_hashes=True,
            )
            if existing is None or existing.get("identity_sha256") != identity_sha256:
                raise ViewerResultError(409, "saved-result identifier collision") from None
            return result_summary(existing)
        published = True
        return result_summary(manifest)
    except ViewerResultError:
        raise
    except Exception as exc:
        raise ViewerResultError(500, "could not save the viewer result") from exc
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)

