"""What the console lists: production, the networks from :data:`PANEL_FIRST_MODEL` on, and the real tiles."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from euclid_polish.eval.real_tiles import listing, tile_entry
from euclid_polish.eval.stored_models import model_list, model_specs, scoring

#: The first network that the console lists. Earlier ones still resolve as specs.
PANEL_FIRST_MODEL = 257


def in_panel(name: str) -> bool:
    """Whether the console lists this network (a name, label or spec)."""
    number = model_specs.model_number(name)
    return number is not None and number >= PANEL_FIRST_MODEL


def is_panel_spec(spec: str) -> bool:
    """Whether the console lists a spec: production, or a listed universal model or milestone."""
    return spec == model_specs.SPEC_PRODUCTION or (
        spec.startswith((model_specs.UNIVERSAL_PREFIX, model_specs.MILESTONE_PREFIX)) and in_panel(spec))


def panel_specs(specs: Sequence[model_list.ModelSpec] | None = None) -> list[model_list.ModelSpec]:
    """The listed ones of ``specs`` (default every spec), in order."""
    return [item for item in (model_list.list_specs() if specs is None else specs)
            if is_panel_spec(item.spec)]


def universal_targets(base: str | None = None) -> dict[str, str]:
    """``{name: folder}`` of the listed universal models with a checkpoint here, by number."""
    return {name: folder for name, folder in scoring.universal_folders(base).items() if in_panel(name)}


def catalog_payload() -> dict[str, Any]:
    """``GET /api/models``: production and the listed specs."""
    specs = model_list.list_specs()
    production = model_list.production_summary(specs)
    return {
        "regime": "starfull",
        "production_kind": production["kind"],
        "production": production,
        "first_model": PANEL_FIRST_MODEL,
        "models": [item.to_dict() for item in panel_specs(specs)],
    }


def sources_payload() -> dict[str, Any]:
    """``GET /api/real/sources``: how many tiles each source has, or why it cannot be read."""
    out = []
    for source in tile_entry.SOURCES:
        try:
            entries = listing.list_entries(source)
            reason = None
        except Exception as exc:  # noqa: BLE001 - one broken source must not hide the others
            entries, reason = [], f"{type(exc).__name__}: {exc}"
        out.append({
            "id": source, **tile_entry.SOURCE_INFO[source], "count": len(entries),
            "model_ready": sum(entry.model_ready for entry in entries),
            "has_jwst": any(entry.has_jwst for entry in entries),
            "ready": bool(entries), "reason": reason,
        })
    return {"sources": out}
