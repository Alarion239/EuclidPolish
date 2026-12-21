"""Checks of a request to save a crop.

Everything here comes from a browser, and most of it is kept in the manifest of the result. Every function
takes a raw value and returns a clean one, or refuses it by name (:class:`~.bundles.ViewerResultError`, status
400).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from euclid_polish.io.tolerant import comma_list
from euclid_polish_lab.web.saved_results.bundles import ViewerResultError
from euclid_polish_lab.web.viewer.display import BHR_FWHM_MAX_ARCSEC, BHR_FWHM_PARAM

#: LR, truth or JWST, and several models.
MAX_TIERS = 8
MAX_ANGULAR_SIDE_ARCSEC = 120.0
_MAX_MODELS = 64
#: Upper limits of the settings of a display stretch.
_DISPLAY_LIMITS = {"knee": 1.0e12, "gain": 1.0e6}

_TOKEN = re.compile(r"^[A-Za-z0-9._+-]{1,220}$")
_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
#: A model spec: "universal:member_279", "milestone:member_257@4000000", "member:member_170·psnr".
_MODEL_SPEC = re.compile(r"^[A-Za-z0-9._+@·-]{1,64}(?::[A-Za-z0-9._+@·-]{1,64})?$")
_TIER_KEY = re.compile(r"^[A-Za-z0-9._+@·:-]{1,120}$")
_CONTROL_CHARACTER = re.compile(r"[\x00-\x1f\x7f]")


def _object(value: object, name: str) -> dict[str, Any]:
    """A JSON object, also one that a form sent as text."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ViewerResultError(400, f"{name} must be valid JSON") from exc
    if not isinstance(value, Mapping):
        raise ViewerResultError(400, f"{name} must be an object")
    return {str(key): item for key, item in value.items()}


def finite_number(value: Any, name: str) -> float:
    message = f"{name} must be a finite number"
    if isinstance(value, bool):
        raise ViewerResultError(400, message)
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ViewerResultError(400, message) from exc
    if not math.isfinite(number):
        raise ViewerResultError(400, message)
    return number


def object_index(value: Any) -> int:
    if isinstance(value, bool):
        raise ViewerResultError(400, "index must be an integer")
    try:
        index = int(value)
    except (TypeError, ValueError) as exc:
        raise ViewerResultError(400, "index must be an integer") from exc
    if index < 0:
        raise ViewerResultError(400, "index must be non-negative")
    return index


def tier_list(value: object) -> list[str]:
    """The keys of the requested tiers, sent as a list, as its JSON text or separated by commas."""
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ViewerResultError(400, "tiers must be valid JSON") from exc
    elif isinstance(value, str):
        value = comma_list(value)
    if not isinstance(value, Sequence) or isinstance(value, (bytes, bytearray, str)):
        raise ViewerResultError(400, "tiers must be a list")
    tiers = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ViewerResultError(400, "every tier must be a non-empty string")
        tiers.append(item.strip())
    if not 1 <= len(tiers) <= MAX_TIERS:
        raise ViewerResultError(400, f"select between 1 and {MAX_TIERS} tiers")
    return tiers


def request_payload(raw: Mapping[str, Any]) -> dict[str, Any]:
    """The body of a request with its parts decoded, whether it came as JSON or as a form."""
    payload = {str(key): value for key, value in raw.items()}
    for name in ("params", "selection", "display"):
        payload[name] = _object(payload.get(name, {}), name)
    payload["tiers"] = tier_list(payload.get("tiers"))
    return payload


def clean_label(value: object, *, name: str, maximum: int, allow_empty: bool) -> str:
    """A label that a person typed, with its white space collapsed."""
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ViewerResultError(400, f"{name} must be a string")
    if _CONTROL_CHARACTER.search(value):
        raise ViewerResultError(400, f"{name} must not contain control characters")
    text = " ".join(value.split())
    if not text and not allow_empty:
        raise ViewerResultError(400, f"{name} must not be empty")
    if len(text) > maximum:
        raise ViewerResultError(400, f"{name} must be at most {maximum} characters")
    return text


# ------------------------------------------------------------------ the parameters of the collection

def _param(key: str, value: str) -> str:
    """The clean value of one parameter of a collection."""
    if key == BHR_FWHM_PARAM:
        if not 0.0 <= finite_number(value, f"viewer parameter {key}") <= BHR_FWHM_MAX_ARCSEC:
            raise ViewerResultError(400, f"viewer parameter {key} is outside its range")
        return value
    if key == "psf_warp":
        if value not in {"0", "1"}:
            raise ViewerResultError(400, "psf_warp must be 0 or 1")
        return value
    if key == "psf_warp_seed":
        try:
            seed = int(value)
        except ValueError:
            seed = -1
        if not 0 <= seed <= 2**32 - 1:
            raise ViewerResultError(400, "psf_warp_seed must be a uint32")
        return value
    if key == "models":
        specs = [part.strip() for part in value.split(",")]
        if len(specs) > _MAX_MODELS or not all(_MODEL_SPEC.fullmatch(spec) for spec in specs):
            raise ViewerResultError(400, "models must be a comma list of model specs")
        return ",".join(specs)
    if not (_NAME if key in {"subset", "source"} else _TOKEN).fullmatch(value):
        raise ViewerResultError(400, f"viewer parameter {key} is invalid")
    return value


def viewer_params(raw: object, allowed: frozenset[str]) -> dict[str, str]:
    """The parameters that the collection was opened with. They name files, so none may hold a path."""
    params = _object(raw, "params")
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ViewerResultError(400, f"unsupported viewer parameter: {unknown[0]}")
    clean = {}
    for key, raw_value in params.items():
        if not isinstance(raw_value, (str, int, float)) or isinstance(raw_value, bool):
            raise ViewerResultError(400, f"viewer parameter {key} must be scalar")
        value = str(raw_value).strip()
        if not value or any(part in value for part in ("/", "\\", "\x00", "..")):
            raise ViewerResultError(400, f"viewer parameter {key} is invalid")
        clean[key] = _param(key, value)
    return clean


# ------------------------------------------------------------------ the selected square

@dataclass(frozen=True)
class Selection:
    """A square of an object.

    ``u`` and ``v`` are its center as fractions of the width and height of ``source_tier`` (None: any tier).
    Its ``side`` is in arcsec or, in the ``relative`` mode, a fraction of the shorter side of the image.
    """

    u: float
    v: float
    mode: Literal["angular", "relative"]
    side: float
    relative_fallback_safe: bool
    source_tier: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "u": self.u,
            "v": self.v,
            "mode": self.mode,
            "angular_side_arcsec": self.side if self.mode == "angular" else None,
            "relative_side": self.side if self.mode == "relative" else None,
            "relative_fallback_safe": self.relative_fallback_safe,
            **({"source_tier": self.source_tier} if self.source_tier is not None else {}),
        }


def crop_selection(raw: object) -> Selection:
    """The selected square, with the names of the manifest or those of the viewer (``angularSide``)."""
    value = _object(raw, "selection")
    u = finite_number(value.get("u"), "selection.u")
    v = finite_number(value.get("v"), "selection.v")
    if not 0.0 <= u <= 1.0 or not 0.0 <= v <= 1.0:
        raise ViewerResultError(400, "selection center must lie in the unit square")
    source_tier = value.get("source_tier", value.get("sourceTier"))
    if source_tier is not None:
        if not isinstance(source_tier, str) or not _TIER_KEY.fullmatch(source_tier.strip()):
            raise ViewerResultError(400, "selection.source_tier is invalid")
        source_tier = source_tier.strip()
    may_be_relative = value.get("relative_fallback_safe", value.get("relativeFallbackSafe")) is True
    angular = value.get("angular_side_arcsec", value.get("angularSide"))
    if angular is not None:
        side = finite_number(angular, "selection.angular_side_arcsec")
        if not 0.0 < side <= MAX_ANGULAR_SIDE_ARCSEC:
            raise ViewerResultError(
                400, f"selection angular side must be in (0, {MAX_ANGULAR_SIDE_ARCSEC:g}] arcsec")
        return Selection(u, v, "angular", side, may_be_relative, source_tier)
    if not may_be_relative:
        raise ViewerResultError(
            400, "selection needs an angular side; relative fallback must be explicitly marked safe")
    side = finite_number(value.get("relative_side", value.get("relativeSide")), "selection.relative_side")
    if not 0.0 < side <= 1.0:
        raise ViewerResultError(400, "selection relative side must be in (0, 1]")
    return Selection(u, v, "relative", side, True, source_tier)


# ------------------------------------------------------------------ how it was shown

def _stretch(settings: Mapping[str, Any], name: str, out_of_range: str) -> dict[str, float]:
    """The ``knee`` and ``gain`` of a display stretch, those that are given."""
    stretch = {}
    for key, maximum in _DISPLAY_LIMITS.items():
        if key in settings:
            stretch[key] = finite_number(settings[key], f"{name}.{key}")
            if not 0.0 < stretch[key] <= maximum:
                raise ViewerResultError(400, out_of_range.format(key=key))
    return stretch


def display_settings(raw: object) -> dict[str, Any]:
    """How the viewer showed the crop. The manifest keeps it as a note; no saved pixel depends on it."""
    value = _object(raw, "display")
    unknown = sorted(set(value) - {"color", "mode", "layout", "knee", "gain", "transfers"})
    if unknown:
        raise ViewerResultError(400, f"unsupported display field: {unknown[0]}")
    settings: dict[str, Any] = {"applied_to_fits": False}
    for key in ("color", "mode", "layout"):
        if key in value:
            if not isinstance(value[key], str) or not _TOKEN.fullmatch(value[key]):
                raise ViewerResultError(400, f"display.{key} is invalid")
            settings[key] = value[key]
    settings |= _stretch(value, "display", "display.{key} is outside the supported range")
    if "transfers" in value:
        settings["transfers"] = _transfers(_object(value["transfers"], "display.transfers"))
    return settings


def _transfers(groups: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """The stretches of the groups of tiers that have one of their own."""
    if len(groups) > 8:
        raise ViewerResultError(400, "display.transfers has too many groups")
    stretches = {}
    for group, raw in groups.items():
        if not _NAME.fullmatch(group):
            raise ViewerResultError(400, "display transfer group is invalid")
        name = f"display.transfers.{group}"
        settings = _object(raw, name)
        if set(settings) - set(_DISPLAY_LIMITS):
            raise ViewerResultError(400, "display transfer settings are invalid")
        stretches[group] = _stretch(settings, name, "display transfer is outside the supported range")
    return stretches
