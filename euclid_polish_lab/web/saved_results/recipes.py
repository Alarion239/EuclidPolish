"""Recipes: one tier of a saved result drawn in one way, written ``tier:mode`` (``sr:VIS_H``).

The modes are a Euclid band in gray, ``VIS_H`` (VIS and H_E as two colors) and ``native`` (the one filter of a
JWST image in gray). The tier is ``dirty``, ``sr``, ``hr`` or ``jwst``, or ``sr@<model spec>`` for the SR
of one model; ``sr`` alone is the first SR of a result.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from euclid_polish_lab.web.saved_results.bundles import (
    LOGICAL_TIER_ORDER,
    MODEL_TIER_PREFIX,
    ViewerResultError,
    model_of,
    ordered_tiers,
)
from euclid_polish_lab.web.viewer.model_names import compact_name

SINGLE_BANDS = ("VIS", "Y_E", "J_E", "H_E")
DISPLAY_MODES = (*SINGLE_BANDS, "VIS_H", "native")
#: The thumbnail of a result is the first of these that it has.
THUMBNAIL_PREFERENCE = ("sr:VIS_H", "dirty:VIS_H", "hr:VIS_H", "sr:VIS", "dirty:VIS", "hr:VIS", "jwst:native")
#: The rows of a sheet for which none were chosen.
_DEFAULT_ROWS = (
    *((tier, mode) for tier in ("dirty", "sr", "hr") for mode in ("VIS", "H_E", "VIS_H")),
    ("jwst", "native"),
)
_TIER_NAMES = {"dirty": "Dirty", "sr": "SR", "hr": "HR", "jwst": "JWST"}
MIXED_MODELS = "mixed models"
#: The label of the one JWST filter a sheet calls its own.
JWST_F200W_LABEL = "JWST F200W (native)"
_MODE_NAMES = {"VIS_H": "VIS + H_E", "native": "Native"}
_MODEL_SPEC = re.compile(r"^[A-Za-z0-9._+@·-]{1,64}(?::[A-Za-z0-9._+@·-]{1,64})?$")


def sr_row_model(manifests: Sequence[Mapping[str, Any]]) -> str | None:
    """The model a plain ``sr`` row is of: the one name all these results share, :data:`MIXED_MODELS` when
    their first SRs differ (or only some say which), None when none says."""
    names = []
    for manifest in manifests:
        entry = manifest.get("files", {}).get("sr")
        if isinstance(entry, Mapping):
            spec = model_of(entry)
            names.append(compact_name(spec) if spec else None)
    if not any(names):
        return None
    return names[0] if len(set(names)) == 1 else MIXED_MODELS


def recipe_label(logical: str, mode: str, sr_model: str | None = None) -> str:
    """The title of a row; ``sr_model`` is :func:`sr_row_model`, for the plain ``sr`` rows."""
    if (logical, mode) == ("jwst", "native"):
        return "JWST F200W"
    if logical.startswith(MODEL_TIER_PREFIX):
        model = compact_name(logical.removeprefix(MODEL_TIER_PREFIX))
        return f"{_MODE_NAMES.get(mode, mode)} SR · {model}"
    title = f"{_MODE_NAMES.get(mode, mode)} {_TIER_NAMES[logical]}"
    return f"{title} · {sr_model}" if logical == "sr" and sr_model else title


def parse_recipe(value: object) -> tuple[str, str]:
    if not isinstance(value, str) or ":" not in value:
        raise ViewerResultError(400, "grid row must have tier:mode form")
    # A model spec has a colon of its own, so the mode is what follows the last one.
    logical, mode = (part.strip() for part in value.rsplit(":", 1))
    if logical.startswith(MODEL_TIER_PREFIX):
        known = _MODEL_SPEC.fullmatch(logical.removeprefix(MODEL_TIER_PREFIX)) is not None
    else:
        logical = logical.lower()
        known = logical in LOGICAL_TIER_ORDER
    if not known or mode not in DISPLAY_MODES:
        raise ViewerResultError(400, "grid row has an unsupported tier or mode")
    return logical, mode


def _tier_modes(logical: str, bands: Sequence[str]) -> list[str]:
    modes = [band for band in SINGLE_BANDS if band in bands]
    if "VIS" in bands and "H_E" in bands:
        modes.append("VIS_H")
    # The label of this mode names the F200W filter of NEXUS, so no other filter and no color image gets it.
    if logical == "jwst" and list(bands) == ["F200W"]:
        modes.append("native")
    return modes


def supported_recipes(manifest: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The ``(tier, mode)`` pairs that a saved result can be drawn with: those of its tiers, then those of
    every model whose SR it holds, by the model's spec."""
    files = manifest.get("files")
    if not isinstance(files, Mapping):
        return []
    plain = [(logical, mode) for logical in LOGICAL_TIER_ORDER
             if isinstance(entry := files.get(logical), Mapping)
             for mode in _tier_modes(logical, entry.get("bands", []))]
    by_model: dict[str, list[str]] = {}
    for name in ordered_tiers(files):
        entry = files[name]
        if name.startswith("sr") and isinstance(entry, Mapping) and (spec := model_of(entry)):
            by_model.setdefault(spec, _tier_modes("sr", entry.get("bands", [])))
    return plain + [(f"{MODEL_TIER_PREFIX}{spec}", mode)
                    for spec, modes in by_model.items() for mode in modes]


def thumbnail_recipe(recipes: Sequence[tuple[str, str]]) -> str | None:
    keys = [f"{logical}:{mode}" for logical, mode in recipes]
    return next((key for key in (*THUMBNAIL_PREFERENCE, *keys) if key in keys), None)


def default_grid_recipes(manifests: Sequence[Mapping[str, Any]]) -> list[tuple[str, str]]:
    """The default rows of a sheet that every one of these results has."""
    supported = [supported_recipes(manifest) for manifest in manifests]
    return [row for row in _DEFAULT_ROWS if supported and all(row in recipes for recipes in supported)]
