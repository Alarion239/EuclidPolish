"""Checks of what a browser sends: the parts of a request to save a crop, and labels."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from euclid_polish.web.helpers import viewer_data
from euclid_polish.web.saved_results.bundles import ViewerResultError
from euclid_polish.web.viewer import display

MAX_TIERS = 4
MAX_ANGULAR_SIDE_ARCSEC = 120.0
_SAFE_TOKEN = re.compile(r"^[A-Za-z0-9._+-]{1,220}$")
_SAFE_SIMPLE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# ``real`` collection model specs (C9): production, member:member_<N>,
# universal:member_<N>, or the spec of any saved output; a comma list of at most 64.
_MODEL_SPEC = re.compile(r"^[A-Za-z0-9._+-]{1,64}(?::[A-Za-z0-9._+-]{1,64})?$")
_TIER_KEY = re.compile(r"^[A-Za-z0-9._+:-]{1,120}$")
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_PARAMS_BY_COLLECTION: dict[str, frozenset[str]] = {
    "sky": frozenset({"subset", viewer_data.BHR_FWHM_PARAM}),
    "cutouts": frozenset(),
    "evaluation": frozenset({viewer_data.BHR_FWHM_PARAM}),
    "archive-fields": frozenset(),
    "real-field": frozenset({"field"}),
    "jwst-euclid": frozenset({"jwst_band"}),
    "nexus-field": frozenset({"field"}),
    "psfs": frozenset({"psf_warp", "psf_warp_seed"}),
    # C9 real tiles: ``m:<spec>`` tiers are the SR panel (one per result).
    "real": frozenset({"source", "models", "jwst_band"}),
}


def _json_object(value: Any, name: str) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ViewerResultError(400, f"{name} must be valid JSON") from exc
    if not isinstance(value, Mapping):
        raise ViewerResultError(400, f"{name} must be an object")
    return {str(key): item for key, item in value.items()}



def _tier_list(value: Any) -> list[str]:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ViewerResultError(400, "tiers must be valid JSON") from exc
        else:
            value = [part.strip() for part in stripped.split(",") if part.strip()]
    if not isinstance(value, Sequence) or isinstance(value, (bytes, bytearray, str)):
        raise ViewerResultError(400, "tiers must be a list")
    tiers = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ViewerResultError(400, "every tier must be a non-empty string")
        tiers.append(item.strip())
    if not tiers or len(tiers) > MAX_TIERS:
        raise ViewerResultError(400, f"select between 1 and {MAX_TIERS} tiers")
    return tiers



def request_payload(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Decode the common JSON/form wire representation into one mapping."""
    payload = {str(key): value for key, value in raw.items()}
    for name in ("params", "selection", "display"):
        payload[name] = _json_object(payload.get(name, {}), name)
    payload["tiers"] = _tier_list(payload.get("tiers"))
    return payload



def finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ViewerResultError(400, f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ViewerResultError(400, f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ViewerResultError(400, f"{name} must be a finite number")
    return number



def viewer_params(collection: str, raw: Any) -> dict[str, str]:
    params = _json_object(raw, "params")
    allowed = _PARAMS_BY_COLLECTION.get(collection)
    if allowed is None:
        raise ViewerResultError(404, "unknown viewer collection")
    unknown = set(params) - allowed
    if unknown:
        raise ViewerResultError(400, f"unsupported viewer parameter: {sorted(unknown)[0]}")

    clean: dict[str, str] = {}
    for key, raw_value in params.items():
        if not isinstance(raw_value, (str, int, float)) or isinstance(raw_value, bool):
            raise ViewerResultError(400, f"viewer parameter {key} must be scalar")
        value = str(raw_value).strip()
        if not value or "/" in value or "\\" in value or "\x00" in value or ".." in value:
            raise ViewerResultError(400, f"viewer parameter {key} is invalid")
        if key == viewer_data.BHR_FWHM_PARAM:
            fwhm = finite_number(value, f"viewer parameter {key}")
            if not 0.0 <= fwhm <= display.BHR_FWHM_MAX_ARCSEC:
                raise ViewerResultError(400, f"viewer parameter {key} is outside its range")
        elif key == "psf_warp":
            if value not in {"0", "1"}:
                raise ViewerResultError(400, "psf_warp must be 0 or 1")
        elif key == "psf_warp_seed":
            try:
                seed = int(value)
            except ValueError as exc:
                raise ViewerResultError(400, "psf_warp_seed must be a uint32") from exc
            if not 0 <= seed <= 2**32 - 1:
                raise ViewerResultError(400, "psf_warp_seed must be a uint32")
        elif key in {"subset", "source"}:
            if not _SAFE_SIMPLE.fullmatch(value):
                raise ViewerResultError(400, f"viewer parameter {key} is invalid")
        elif key == "models":
            specs = [part.strip() for part in value.split(",")]
            if (not specs or len(specs) > 64
                    or any(not _MODEL_SPEC.fullmatch(spec) for spec in specs)):
                raise ViewerResultError(400, "models must be a comma list of model specs")
            value = ",".join(specs)
        elif not _SAFE_TOKEN.fullmatch(value):
            raise ViewerResultError(400, f"viewer parameter {key} is invalid")
        clean[key] = value
    return clean



def crop_selection(raw: Any) -> dict[str, Any]:
    value = _json_object(raw, "selection")
    u = finite_number(value.get("u"), "selection.u")
    v = finite_number(value.get("v"), "selection.v")
    if not 0.0 <= u <= 1.0 or not 0.0 <= v <= 1.0:
        raise ViewerResultError(400, "selection center must lie in the unit square")

    angular_raw = value.get("angular_side_arcsec", value.get("angularSide"))
    relative_raw = value.get("relative_side", value.get("relativeSide"))
    fallback_safe = value.get(
        "relative_fallback_safe", value.get("relativeFallbackSafe", False),
    ) is True
    # The tier the selection was made on (the viewer's ``sourceTier``): its
    # (u, v) is resolved there and mapped to the other tiers through the WCS.
    source_raw = value.get("source_tier", value.get("sourceTier"))
    source_tier: dict[str, str] = {}
    if source_raw is not None:
        if not isinstance(source_raw, str) or not _TIER_KEY.fullmatch(source_raw.strip()):
            raise ViewerResultError(400, "selection.source_tier is invalid")
        source_tier = {"source_tier": source_raw.strip()}

    if angular_raw is not None:
        angular = finite_number(angular_raw, "selection.angular_side_arcsec")
        if not 0.0 < angular <= MAX_ANGULAR_SIDE_ARCSEC:
            raise ViewerResultError(
                400,
                f"selection angular side must be in (0, {MAX_ANGULAR_SIDE_ARCSEC:g}] arcsec",
            )
        return {
            "u": u,
            "v": v,
            "mode": "angular",
            "angular_side_arcsec": angular,
            "relative_side": None,
            "relative_fallback_safe": fallback_safe,
            **source_tier,
        }

    if not fallback_safe:
        raise ViewerResultError(
            400,
            "selection needs an angular side; relative fallback must be explicitly marked safe",
        )
    relative = finite_number(relative_raw, "selection.relative_side")
    if not 0.0 < relative <= 1.0:
        raise ViewerResultError(400, "selection relative side must be in (0, 1]")
    return {
        "u": u,
        "v": v,
        "mode": "relative",
        "angular_side_arcsec": None,
        "relative_side": relative,
        "relative_fallback_safe": True,
        **source_tier,
    }



def display_settings(raw: Any) -> dict[str, Any]:
    """Keep a small, finite display-provenance block without applying it."""
    value = _json_object(raw, "display")
    unknown = set(value) - {"color", "mode", "layout", "knee", "gain", "transfers"}
    if unknown:
        raise ViewerResultError(400, f"unsupported display field: {sorted(unknown)[0]}")
    out: dict[str, Any] = {"applied_to_fits": False}
    for key in ("color", "mode", "layout"):
        if key not in value:
            continue
        item = value[key]
        if not isinstance(item, str) or not _SAFE_TOKEN.fullmatch(item):
            raise ViewerResultError(400, f"display.{key} is invalid")
        out[key] = item
    for key, maximum in (("knee", 1.0e12), ("gain", 1.0e6)):
        if key not in value:
            continue
        item = finite_number(value[key], f"display.{key}")
        if not 0.0 < item <= maximum:
            raise ViewerResultError(400, f"display.{key} is outside the supported range")
        out[key] = item

    if "transfers" in value:
        transfers = _json_object(value["transfers"], "display.transfers")
        if len(transfers) > 8:
            raise ViewerResultError(400, "display.transfers has too many groups")
        clean_transfers: dict[str, dict[str, float]] = {}
        for group, settings_raw in transfers.items():
            if not _SAFE_SIMPLE.fullmatch(group):
                raise ViewerResultError(400, "display transfer group is invalid")
            settings = _json_object(settings_raw, f"display.transfers.{group}")
            if set(settings) - {"knee", "gain"}:
                raise ViewerResultError(400, "display transfer settings are invalid")
            clean: dict[str, float] = {}
            for key, maximum in (("knee", 1.0e12), ("gain", 1.0e6)):
                if key in settings:
                    item = finite_number(settings[key], f"display.transfers.{group}.{key}")
                    if not 0.0 < item <= maximum:
                        raise ViewerResultError(400, "display transfer is outside the supported range")
                    clean[key] = item
            clean_transfers[group] = clean
        out["transfers"] = clean_transfers
    return out



def clean_label(value: Any, *, name: str, maximum: int, allow_empty: bool) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ViewerResultError(400, f"{name} must be a string")
    text = " ".join(value.split()) if not _CONTROL_CHARS.search(value) else None
    if text is None:
        raise ViewerResultError(400, f"{name} must not contain control characters")
    if not text and not allow_empty:
        raise ViewerResultError(400, f"{name} must not be empty")
    if len(text) > maximum:
        raise ViewerResultError(400, f"{name} must be at most {maximum} characters")
    return text

