"""``real``: the real tiles of one source, with the SR of every model that ran on them.

``?source=`` names the source of the tiles. ``?models=`` is a comma list of model specs, each one an
``m:<spec>`` tier; the default is every spec with an output in the source. The outputs of a tile are those
of the output store and the older ones saved beside its images (``tile_results.tile_outputs``).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.io.tolerant import as_int
from euclid_polish_lab.eval.real_tiles import listing, tile_entry, tile_results
from euclid_polish_lab.eval.stored_models import model_list, model_specs, output_store
from euclid_polish_lab.image.wcs_keywords import celestial_wcs_keywords
from euclid_polish_lab.web.helpers import panel
from euclid_polish_lab.web.viewer.collection import Collection, Params, Served, ViewerError, item_at
from euclid_polish_lab.web.viewer.display import ASINH_KNEE_E, BAND_NAMES, plain_label, robust_display_scale
from euclid_polish_lab.web.viewer.headers import pixel_scale_of, unit_from_header
from euclid_polish_lab.web.viewer.model_names import compact_name, model_name, output_maker
from euclid_polish_lab.web.viewer.saved_images import approximate_color_band

#: Names for outputs that no longer have a model: those of averages and of combined networks still open.
_KIND_NAMES = {
    model_specs.SPEC_PRODUCTION: "Production",
    model_specs.SPEC_MEAN: "Mean",
    model_specs.SPEC_RBF: "RBF",
}


def _source(params: Params) -> str:
    try:
        return listing.tile_source((params.get("source") or "").strip()).id
    except tile_entry.RealTileError as exc:
        raise ViewerError(404, str(exc)) from exc


# ------------------------------------------------------------------ models and their tiers

def _spec_order(spec: str) -> tuple[int, list[int | str]]:
    """Production, universal models, milestones, then the rest; by number (@200000 before @1000000)."""
    groups = (model_specs.SPEC_PRODUCTION, model_specs.UNIVERSAL_PREFIX, model_specs.MILESTONE_PREFIX)
    group = next((rank for rank, prefix in enumerate(groups) if spec.startswith(prefix)), len(groups))
    return group, [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", spec)]


def _default_specs(outputs: Sequence[Mapping[str, Any]]) -> list[str]:
    """The specs with an output on some tile, without the models before :data:`.panel.PANEL_FIRST_MODEL`
    (``?models=`` still shows those)."""
    return sorted({spec for tile in outputs for spec in tile if panel.is_panel_spec(spec)}, key=_spec_order)


def _specs(params: Params, outputs: Sequence[Mapping[str, Any]]) -> list[str]:
    raw = params.get("models")
    if not raw:
        return _default_specs(outputs)
    try:
        return model_specs.parse_specs(raw)
    except ValueError as exc:
        raise ViewerError(400, str(exc)) from exc


def _spec_label(spec: str) -> str:
    """The name of a spec outside the model list ("Universal 211"), the spec itself when it has none."""
    try:
        return model_specs.spec_label(spec)
    except ValueError:
        return spec


def _members_text(counts: list[int]) -> str:
    """"4 members", "10 or 20 members", "10–30 members"; empty when no count is known."""
    if not counts:
        return ""
    if len(counts) == 1:
        return f"{counts[0]} member{'' if counts[0] == 1 else 's'}"
    if len(counts) == 2:
        return f"{counts[0]} or {counts[1]} members"
    return f"{counts[0]}–{counts[-1]} members"


def _one_maker(spec: str, records: Sequence[tuple[Mapping[str, Any], str]]) -> str | None:
    """The model that made every one of these production outputs, None when they differ or do not say."""
    makers = {output_maker(spec, meta) for meta, _state in records}
    return next(iter(makers)) if len(makers) == 1 else None


#: The chip's name of a production tier whose tiles do not all show one recorded model.
_PRODUCTION_SR = "Production SR"


def _production_makers(records: Sequence[tuple[Mapping[str, Any], str]]) -> str | None:
    """"Production SR (279 on 12 tiles, 257 on 433)" when the production outputs are not all of one recorded
    model, so that none is named for the others; None when one model made them all."""
    makers = [output_maker(model_specs.SPEC_PRODUCTION, meta) for meta, _state in records]
    if not makers or (makers[0] is not None and len(set(makers)) == 1):
        return None
    known = Counter(int(maker.rsplit("_", 1)[1]) for maker in makers if maker is not None)
    if not known:
        legacy = any(meta.get("legacy") for meta, _state in records)
        return None if legacy else f"{_PRODUCTION_SR} (model not recorded)"
    counts = [(str(number), known[number]) for number in sorted(known, reverse=True)]
    if len(makers) > sum(known.values()):
        counts.append(("not recorded", len(makers) - sum(known.values())))
    first = f"{counts[0][0]} on {counts[0][1]} tile{'' if counts[0][1] == 1 else 's'}"
    return f"{_PRODUCTION_SR} ({', '.join([first, *(f'{name} on {count}' for name, count in counts[1:])])})"


def model_tier_label(spec: str, catalog_label: str | None,
                     records: Sequence[tuple[Mapping[str, Any], str]]) -> str:
    """The label of a model's tier over the tiles that have its output, as ``(sidecar, state)`` per tile.

    A model is named by :func:`.model_names.model_name`; ``production`` by the model that made its outputs,
    with "production" beside it while they are current and "stale" once none is.
    An output saved beside its images may come from another model than the one that has this spec now. If all
    outputs do, the label names what they are ("RBF (10 members, legacy)"); if some do, it says how many.
    """
    if spec == model_specs.SPEC_PRODUCTION and (mixed := _production_makers(records)):
        return mixed
    maker = _one_maker(spec, records)
    named = model_name(maker or spec)
    base = named if named != (maker or spec) else plain_label(catalog_label or _spec_label(spec))
    if base.startswith("Mean of "):
        # The chip shows the part before " · ", the tooltip all of it.
        base = f"Mean · {base.removeprefix('Mean of ')}"
    older = [meta for meta, state in records if meta.get("legacy") and state != "current"]
    if not older:
        states = {state for _meta, state in records}
        if maker and states == {"current"}:
            return f"{base} · {model_specs.SPEC_PRODUCTION}"
        return f"{base} · stale" if maker and states == {"stale"} else base
    if len(older) < len(records):
        return f"{base} (a legacy SR on {len(older)} of {len(records)} tiles)"
    name = base if maker else _KIND_NAMES.get(spec) or base.split(" · ")[0]
    # One model made it: its number says more than a count of members.
    members = "" if maker else _members_text(
        sorted({count for meta in older if (count := as_int(meta.get("member_count")))}))
    return f"{name} ({members}, legacy)" if members else f"{name} (legacy)"


def _tier_short_label(spec: str, records: Sequence[tuple[Mapping[str, Any], str]]) -> str | None:
    """The chip's name where it differs from the start of the label: "257 @ 4M" for a milestone."""
    if spec == model_specs.SPEC_PRODUCTION and _production_makers(records):
        return _PRODUCTION_SR
    named = _one_maker(spec, records) or spec
    return compact_name(named) if compact_name(named) != named else None


def _nexus_color_bands() -> dict[str, dict[str, Any]]:
    """The color constants of the NIRCam filter matched to each Euclid band, with its ``euclid_band``."""
    bands = {}
    for euclid_band, name in Config.JWST_PARTNER_FILTER.items():
        described = approximate_color_band({"filter": name})
        if described is not None:
            bands[name] = {**described[1], "euclid_band": euclid_band}
    return bands


# ------------------------------------------------------------------ meta

def _model_tier(spec: str, item: model_list.ModelSpec | None, outputs: Sequence[Mapping[str, Any]],
                current: Mapping[str, str | None]) -> dict[str, Any]:
    records = [(tile[spec], output_store.output_state(tile[spec], current))
               for tile in outputs if spec in tile]
    short = _tier_short_label(spec, records)
    return {
        "key": f"m:{spec}",
        "label": model_tier_label(spec, item.label if item else None, records),
        **({"short_label": short} if short else {}),
        "unit": "e-",
        "spec": spec,
        "available": bool(item and item.available),
    }


def _tile_object(entry: tile_entry.TileEntry, outputs: Mapping[str, Any], specs: Sequence[str],
                 current: Mapping[str, str | None]) -> dict[str, Any]:
    states = {spec: output_store.output_state(outputs[spec], current) for spec in specs if spec in outputs}
    return {
        "id": entry.id,
        "label": entry.label,
        **({"ra": entry.ra, "dec": entry.dec} if entry.ra is not None and entry.dec is not None else {}),
        "field": entry.field,
        "ref": entry.ref,
        "tiers": ["lr", *(["jwst"] if entry.has_jwst else []), *(f"m:{spec}" for spec in states)],
        "model_states": states,
        "legacy_models": [spec for spec in states if outputs[spec].get("legacy")],
        "model_ready": entry.model_ready,
    }


def _meta(params: Params) -> dict[str, Any]:
    source = _source(params)
    entries = listing.list_entries(source)
    catalog = {item.spec: item for item in model_list.list_specs()}
    current = {spec: item.fingerprint for spec, item in catalog.items()}
    outputs = [tile_results.tile_outputs(entry, current) for entry in entries]
    specs = _specs(params, outputs)
    is_nexus = source == "nexus"
    has_jwst = any(entry.has_jwst for entry in entries)
    tiers: list[dict[str, Any]] = [{"key": "lr", "label": "LR · Euclid", "unit": "e-"}]
    if has_jwst:
        label = "JWST · the filter matched to the shown band (native)" if is_nexus else "JWST (native)"
        tiers.append({"key": "jwst", "label": label, "unit": "MJy/sr"})
    tiers += [_model_tier(spec, catalog.get(spec), outputs, current) for spec in specs]
    return {
        "count": len(entries),
        "tiers": tiers,
        "default_tier": "lr",
        **({"extra_color_bands": _nexus_color_bands()} if is_nexus and has_jwst else {}),
        "band_names": list(BAND_NAMES),
        "source": source,
        "models": specs,
        "transfer_groups": ["euclid", "jwst"] if has_jwst else ["euclid"],
        "missing_tier_labels": {f"m:{spec}": "Run this model (Sky › Compare)" for spec in specs},
        "objects": [_tile_object(entry, tile, specs, current)
                    for entry, tile in zip(entries, outputs, strict=True)],
    }


# ------------------------------------------------------------------ cubes

def _lr_cube(entry: tile_entry.TileEntry) -> Served:
    try:
        tile = listing.get_tile(entry.source, entry.id, entry=entry)
    except tile_entry.RealTileError as exc:
        raise ViewerError(exc.code, str(exc)) from exc
    return tile.lr_e, {
        "label": f"LR · {entry.label}",
        "asinh": ASINH_KNEE_E,
        "pixscale": float(entry.pixscale),
        "bands": list(entry.bands),
        "transfer_group": "euclid",
        "unit": "e-",
        "wcs": celestial_wcs_keywords(tile.wcs_header),
    }


def _jwst_cube(entry: tile_entry.TileEntry, wanted: str) -> Served:
    """The JWST images of a tile.

    A pair shows one filter. A NEXUS tile shows all filters, on the grid of its own one, as channels of one
    cube, so that the band switch of the viewer finds the filter of each Euclid band."""
    planes = listing.jwst_planes(entry)
    if not planes:
        raise ViewerError(404, f"{entry.ref} has no JWST image")
    if entry.source == "nexus":
        grid = planes[-1]
        shown = [plane for plane in planes if plane["data"].shape == grid["data"].shape]
        available = [plane["band"] for plane in shown]
        label = f"JWST {'·'.join(available)} (native)"
    else:
        grid = next((plane for plane in planes if plane["band"].upper() == wanted), planes[0])
        shown = [grid]
        available = [plane["band"] for plane in planes]
        label = f"JWST {grid['band']} (native)"
    cube = np.stack([np.asarray(plane["data"], np.float32) for plane in shown], axis=-1)
    return cube, {
        "label": label,
        "asinh": 100.0,
        "pixscale": pixel_scale_of(grid["header"]),
        "bands": [plane["band"] for plane in shown],
        "display_scale": robust_display_scale(cube),
        "transfer_group": "jwst",
        "unit": unit_from_header(grid["header"], default=grid["unit"]),
        "wcs": celestial_wcs_keywords(grid["header"]),
        "jwst_bands": available,
    }


def _model_cube(entry: tile_entry.TileEntry, raw_spec: str) -> Served:
    """The saved SR of one model on a tile."""
    current = model_list.current_fingerprints()
    try:
        spec = model_specs.canonical_spec(raw_spec)
    except ValueError as exc:
        raise ViewerError(400, str(exc)) from exc
    try:
        cube, header, meta = tile_results.load_output(entry, spec, current=current.get(spec))
    except ValueError as exc:
        raise ViewerError(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise ViewerError(404, f"{spec} has not been run on {entry.ref} yet") from exc
    state = output_store.output_state(meta, current)
    maker = output_maker(spec, meta)
    named = model_name(maker or spec)
    return cube, {
        "label": ((named if named != (maker or spec) else plain_label(str(meta.get("label") or spec)))
                  + (f" · {model_specs.SPEC_PRODUCTION}" if maker and state == "current" else "")
                  + (" · legacy" if meta.get("legacy") else "")
                  + ("" if state == "current" else f" · {state}")),
        **({"made_by": maker} if maker else {}),
        "asinh": ASINH_KNEE_E,
        "pixscale": float(entry.pixscale) / output_store.SR_FACTOR,
        "bands": list(BAND_NAMES[:cube.shape[-1]]),
        "transfer_group": "euclid",
        "unit": "e-",
        "wcs": celestial_wcs_keywords(header),
        "model_state": state,
        "legacy": bool(meta.get("legacy")),
    }


def _cube(index: int, tier: str, params: Params) -> Served:
    entry = item_at(listing.list_entries(_source(params)), index, "real tile index out of range")
    if tier == "lr":
        return _lr_cube(entry)
    if tier == "jwst":
        return _jwst_cube(entry, (params.get("jwst_band") or "").strip().upper())
    if tier.startswith("m:"):
        return _model_cube(entry, tier[2:])
    raise ViewerError(400, f"bad real-tile tier {tier!r} (lr, jwst, m:<spec>)")


COLLECTION = Collection("real", _meta, _cube, real_sky=True,
                        saved_params=frozenset({"source", "models", "jwst_band"}))
