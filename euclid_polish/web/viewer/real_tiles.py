"""``real``: the real tiles of one source, with the SR of every model that ran on them.

``?source=`` names the source of the tiles. ``?models=`` is a comma list of model specs, each one an
``m:<spec>`` tier; the default is every spec with an output in the source. The outputs of a tile are those of
the output store and the older ones saved beside its images (``tile_results.tile_outputs``).
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Mapping
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.eval.real_tiles import (
    listing,
    tile_entry,
    tile_results,
)
from euclid_polish.eval.stored_models import model_list, model_specs, output_store
from euclid_polish.image.wcs_keywords import celestial_wcs_keywords
from euclid_polish.web.helpers import panel
from euclid_polish.web.viewer.collection import Collection, ViewerError
from euclid_polish.web.viewer.display import BAND_NAMES, plain_label, robust_display_scale
from euclid_polish.web.viewer.headers import pixscale_of, unit_from_header
from euclid_polish.web.viewer.saved_images import approximate_color_band

_SPEC_ORDER = ("production",)
#: Default tier order after production: universal models, milestones.
_SPEC_PREFIX_ORDER = (model_specs.UNIVERSAL_PREFIX, model_specs.MILESTONE_PREFIX)


def _source(params: dict[str, str]) -> str:
    source = (params.get("source") or "").strip()
    try:
        return listing.tile_source(source).id
    except tile_entry.RealTileError as exc:
        raise ViewerError(404, str(exc)) from exc


def _default_specs(outputs: list[dict[str, Any]]) -> list[str]:
    """The specs with an output on some tile that the panel lists: production
    and the models from :data:`.panel.PANEL_FIRST_MODEL` on (older
    outputs stay on disk; ``?models=`` still names any spec)."""
    seen = {spec for tile in outputs for spec in tile if panel.is_panel_spec(spec)}

    def order(spec: str) -> tuple[int, list]:
        # natural order: milestone:member_257@200000 before …@1000000
        natural = [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", spec)]
        if spec in _SPEC_ORDER:
            return _SPEC_ORDER.index(spec), natural
        rank = next((i for i, prefix in enumerate(_SPEC_PREFIX_ORDER)
                     if spec.startswith(prefix)), len(_SPEC_PREFIX_ORDER))
        return len(_SPEC_ORDER) + rank, natural

    return sorted(seen, key=order)


def _specs(params: dict[str, str], outputs: list[dict[str, Any]]) -> list[str]:
    raw = params.get("models")
    if not raw:
        return _default_specs(outputs)
    try:
        return model_specs.parse_specs(raw)
    except ValueError as exc:
        raise ViewerError(400, str(exc)) from exc


#: The name of a core spec in a legacy tier's label ("RBF (10 members, legacy)").
_SPEC_NAMES = {model_specs.SPEC_PRODUCTION: "Production", model_specs.SPEC_MEAN: "Mean",
               model_specs.SPEC_RBF: "RBF"}


def _spec_label(spec: str) -> str:
    """A spec's name without the catalogue: "Member 170·psnr", "Universal
    211" for a ``member:`` / ``universal:`` spec, else the spec itself."""
    try:
        return model_specs.spec_label(spec)
    except ValueError:
        return spec


def _members_text(counts: list[int]) -> str:
    """"4 members", "10 or 20 members", "10–30 members" ("" when unknown)."""
    if not counts:
        return ""
    if len(counts) == 1:
        return f"{counts[0]} member{'' if counts[0] == 1 else 's'}"
    if len(counts) == 2:
        return f"{counts[0]} or {counts[1]} members"
    return f"{counts[0]}–{counts[-1]} members"


def model_tier_label(spec: str, catalog_label: str | None,
                     records: list[tuple[Mapping[str, Any], str]]) -> str:
    """The tier label of a model spec over the tiles that have its output
    (``records`` = ``(sidecar, state)`` per tile). A legacy output that is not
    the current model (an older poster / NEXUS run) is NOT the catalogue's
    model: when every output is one, the label names what is served — the
    kind, the member count(s) and "legacy"; when only some are, it says how
    many. A member or universal model no longer in the catalogue keeps its
    catalogue name ("Universal 211")."""
    base = plain_label(catalog_label or _spec_label(spec))
    if base.startswith("Mean of "):
        # the chip is the part before " · ": "Mean", the tooltip "Mean · 30 starfull members"
        base = f"Mean · {base.removeprefix('Mean of ')}"
    older = [meta for meta, state in records if meta.get("legacy") and state != "current"]
    if not older:
        return base
    if len(older) < len(records):
        return f"{base} (a legacy SR on {len(older)} of {len(records)} tiles)"
    name = _SPEC_NAMES.get(spec) or base.split(" · ")[0]
    counts: set[int] = set()
    for meta in older:
        with contextlib.suppress(TypeError, ValueError):
            if meta.get("member_count"):
                counts.add(int(meta["member_count"]))
    members = _members_text(sorted(counts))
    return f"{name} ({members}, legacy)" if members else f"{name} (legacy)"


def _nexus_color_bands() -> dict[str, dict[str, Any]]:
    """Colour-meta entries of the NIRCam filters matched to the Euclid bands:
    display-only (no invented AB zero point), each naming its ``euclid_band``."""
    out = {}
    for band, name in Config.JWST_PARTNER_FILTER.items():
        described = approximate_color_band({"filter": name})
        if described is not None:
            out[name] = {**described[1], "euclid_band": band}
    return out


def _meta(params: dict[str, str]) -> dict[str, Any]:
    source = _source(params)
    entries = listing.list_entries(source)
    catalog = {item.spec: item for item in model_list.list_specs()}
    current = {spec: item.fingerprint for spec, item in catalog.items()}
    tile_outputs = [tile_results.tile_outputs(entry, current) for entry in entries]
    specs = _specs(params, tile_outputs)
    has_jwst = any(entry.has_jwst for entry in entries)
    tiers: list[dict[str, Any]] = [{"key": "lr", "label": "LR · Euclid", "unit": "e-"}]
    if has_jwst:
        label = ("NEXUS · the filter matched to the shown band (native)" if source == "nexus"
                 else "JWST (native)")
        tiers.append({"key": "jwst", "label": label, "unit": "MJy/sr"})
    for spec in specs:
        item = catalog.get(spec)
        records = [(outputs[spec], output_store.output_state(outputs[spec], current))
                   for outputs in tile_outputs if spec in outputs]
        label = model_tier_label(spec, item.label if item else None, records)
        tiers.append({"key": f"m:{spec}", "label": label,
                      "unit": "e-", "spec": spec,
                      "available": bool(item and item.available)})
    objects = []
    for entry, outputs in zip(entries, tile_outputs, strict=True):
        states = {spec: output_store.output_state(outputs[spec], current)
                  for spec in specs if spec in outputs}
        objects.append({
            "id": entry.id, "label": entry.label,
            **({"ra": entry.ra, "dec": entry.dec}
               if entry.ra is not None and entry.dec is not None else {}),
            "field": entry.field, "ref": entry.ref,
            "tiers": (["lr"] + (["jwst"] if entry.has_jwst else [])
                      + [f"m:{spec}" for spec in states]),
            "model_states": states,
            "legacy_models": [spec for spec in states if outputs[spec].get("legacy")],
            "model_ready": entry.model_ready,
        })
    return {
        "count": len(objects), "tiers": tiers, "default_tier": "lr",
        **({"extra_color_bands": _nexus_color_bands()} if source == "nexus" and has_jwst else {}),
        "band_names": list(BAND_NAMES), "source": source, "models": specs,
        "transfer_groups": ["euclid", "jwst"] if has_jwst else ["euclid"],
        "missing_tier_labels": {f"m:{spec}": "Run this model (Sky › Compare)"
                                for spec in specs},
        "objects": objects,
    }


def _entry(index: int, params: dict[str, str]) -> tile_entry.TileEntry:
    entries = listing.list_entries(_source(params))
    if not 0 <= index < len(entries):
        raise ViewerError(404, "real tile index out of range")
    return entries[index]


def _nexus_jwst_cube(planes: list[dict[str, Any]]):
    """A NEXUS tile's NIRCam filters as ONE cube on the F200W tile grid (the
    matched filters are resampled onto it), planes in Euclid band order
    (F090W, F115W, F150W, F200W): the band switch shows the filter matched
    to the shown Euclid band (colour-meta ``euclid_band``)."""
    reference = planes[-1]                        # the field's own filter (jwst_file)
    usable = [plane for plane in planes if plane["data"].shape == reference["data"].shape]
    cube = np.stack([np.asarray(p["data"], np.float32) for p in usable], axis=-1)
    names = [p["band"] for p in usable]
    return cube, {
        "label": f"NEXUS {'·'.join(names)} (native)", "asinh": 100.0,
        "pixscale": pixscale_of(reference["header"], 0.0), "bands": names,
        "display_scale": robust_display_scale(cube), "transfer_group": "jwst",
        "unit": unit_from_header(reference["header"], default=reference["unit"]),
        "wcs": celestial_wcs_keywords(reference["header"]),
        "jwst_bands": names,
    }


def _cube(index: int, tier: str, params: dict[str, str]):
    entry = _entry(index, params)
    if tier == "lr":
        try:
            tile = listing.get_tile(entry.source, entry.id, entry=entry)
        except tile_entry.RealTileError as exc:
            raise ViewerError(exc.code, str(exc)) from exc
        return tile.lr_e, {
            "label": f"LR · {entry.label}", "asinh": float(Config.STRETCH_SCALE_E),
            "pixscale": float(entry.pixscale), "bands": list(entry.bands),
            "transfer_group": "euclid", "unit": "e-",
            "wcs": celestial_wcs_keywords(tile.wcs_header),
        }
    if tier == "jwst":
        planes = listing.jwst_planes(entry)
        if not planes:
            raise ViewerError(404, f"{entry.ref} has no JWST image")
        if entry.source == "nexus":
            return _nexus_jwst_cube(planes)
        wanted = (params.get("jwst_band") or "").strip().upper()
        plane = next((p for p in planes if p["band"].upper() == wanted), planes[0])
        cube = np.asarray(plane["data"], np.float32)[..., None]
        return cube, {
            "label": f"JWST {plane['band']} (native)", "asinh": 100.0,
            "pixscale": pixscale_of(plane["header"], 0.0), "bands": [plane["band"]],
            "display_scale": robust_display_scale(cube), "transfer_group": "jwst",
            "unit": unit_from_header(plane["header"], default=plane["unit"]),
            "wcs": celestial_wcs_keywords(plane["header"]),
            "jwst_bands": [p["band"] for p in planes],
        }
    if tier.startswith("m:"):
        current = model_list.current_fingerprints()
        try:
            spec = model_specs.canonical_spec(tier[2:])
            cube, header, meta = tile_results.load_output(entry, spec, current=current.get(spec))
        except ValueError as exc:
            raise ViewerError(400, str(exc)) from exc
        except FileNotFoundError as exc:
            raise ViewerError(404, f"{spec} has not been run on {entry.ref} yet") from exc
        state = output_store.output_state(meta, current)
        return cube, {
            "label": (plain_label(f"{meta.get('label') or spec}")
                      + (" · legacy" if meta.get("legacy") else "")
                      + ("" if state == "current" else f" · {state}")),
            "asinh": float(Config.STRETCH_SCALE_E),
            "pixscale": float(entry.pixscale) / output_store.SR_FACTOR,
            "bands": list(BAND_NAMES[:cube.shape[-1]]), "transfer_group": "euclid",
            "unit": "e-", "wcs": celestial_wcs_keywords(header),
            "model_state": state, "legacy": bool(meta.get("legacy")),
        }
    raise ViewerError(400, f"bad real-tile tier {tier!r} (lr, jwst, m:<spec>)")


COLLECTION = Collection("real", _meta, _cube)
