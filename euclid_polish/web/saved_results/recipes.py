"""What can be drawn from a saved result: a tier in one way of showing it (``tier:mode``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from euclid_polish.web.saved_results.bundles import LOGICAL_TIER_ORDER, ViewerResultError

#: A sheet row's rendering: one Euclid band in grey (VIS, Y_E, J_E, H_E), the
#: VIS + H_E false colour, or a JWST tile's native grey.
SINGLE_BANDS = ("VIS", "Y_E", "J_E", "H_E")
DISPLAY_MODES = (*SINGLE_BANDS, "VIS_H", "native")
#: The thumbnail recipe of a result: the first of these it supports.
THUMBNAIL_PREFERENCE = (
    "sr:VIS_H", "dirty:VIS_H", "hr:VIS_H", "sr:VIS", "dirty:VIS", "hr:VIS", "jwst:native",
)


def recipe_label(logical: str, mode: str) -> str:
    if logical == "jwst" and mode == "native":
        return "NEXUS F200W"
    suffix = {"dirty": "Dirty", "sr": "SR", "hr": "HR", "jwst": "JWST"}[logical]
    prefix = {**{band: band for band in SINGLE_BANDS}, "VIS_H": "VIS + H_E", "native": "Native"}[mode]
    return f"{prefix} {suffix}"



def parse_recipe(value: str) -> tuple[str, str]:
    if not isinstance(value, str) or value.count(":") != 1:
        raise ViewerResultError(400, "grid row must have tier:mode form")
    logical, mode = (part.strip() for part in value.split(":", 1))
    logical = logical.lower()
    if logical not in LOGICAL_TIER_ORDER or mode not in DISPLAY_MODES:
        raise ViewerResultError(400, "grid row has an unsupported tier or mode")
    return logical, mode



def supported_recipes(manifest: Mapping[str, Any]) -> list[dict[str, str]]:
    files = manifest.get("files", {})
    recipes = []
    for logical in LOGICAL_TIER_ORDER:
        entry = files.get(logical) if isinstance(files, Mapping) else None
        if not isinstance(entry, Mapping):
            continue
        bands = set(entry.get("bands", []))
        modes = [band for band in SINGLE_BANDS if band in bands]
        if {"VIS", "H_E"} <= bands:
            modes.append("VIS_H")
        # The real-data A4 preset is specifically a NEXUS F200W comparison.
        # Do not silently relabel another JWST filter (or an approximate RGB
        # composite) as F200W.
        if logical == "jwst" and bands == {"F200W"} and len(entry.get("bands", [])) == 1:
            modes.append("native")
        for mode in modes:
            recipes.append({
                "tier": logical,
                "mode": mode,
                "key": f"{logical}:{mode}",
                "label": recipe_label(logical, mode),
            })
    return recipes



def thumbnail_recipe(recipe_keys: Sequence[str]) -> str | None:
    for key in THUMBNAIL_PREFERENCE:
        if key in recipe_keys:
            return key
    return recipe_keys[0] if recipe_keys else None



def default_grid_recipes(manifests: Sequence[Mapping[str, Any]]) -> list[tuple[str, str]]:
    supported_by_result = [
        {(recipe["tier"], recipe["mode"]) for recipe in supported_recipes(manifest)}
        for manifest in manifests
    ]
    supported = set.intersection(*supported_by_result) if supported_by_result else set()
    preferred = [
        ("dirty", "VIS"),
        ("dirty", "H_E"),
        ("dirty", "VIS_H"),
        ("sr", "VIS"),
        ("sr", "H_E"),
        ("sr", "VIS_H"),
        ("hr", "VIS"),
        ("hr", "H_E"),
        ("hr", "VIS_H"),
        ("jwst", "native"),
    ]
    return [recipe for recipe in preferred if recipe in supported]

