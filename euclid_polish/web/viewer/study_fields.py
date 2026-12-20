"""``study``: the fields attached to a model study.

``?study=<id>`` names the study. The cubes of a field are served once "Fetch field" has copied it from
holylabs into the local cache; before that a cube is a 404 that says so, because the viewer never starts a
fetch. ``sr`` is the combined SR of the study and ``member<i>`` the SR of its i-th network.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.studies.cache import CORE_PRODUCTS, FieldCache, member_product
from euclid_polish.studies.store import StudyError, StudyStore
from euclid_polish.training.target_blur import blur_target_array
from euclid_polish.web.viewer.collection import Collection, ViewerError
from euclid_polish.web.viewer.display import BAND_NAMES, as_hwc

_TIERS = [
    {"key": "lr", "label": "LR", "unit": "e-"},
    {"key": "sr", "label": "SR · production gate", "unit": "e-"},
    {"key": "mean", "label": "Mean of members", "unit": "e-"},
    {"key": "hr", "label": "HR", "unit": "e-"},
    {"key": "bhr", "label": "BHR (blurred HR)", "unit": "e-"},
    {"key": "mask", "label": "Blackout holes", "unit": "arb"},
]
_PRODUCTS = {"lr": "lr", "sr": "gate", "mean": "mean", "hr": "hr", "mask": "mask"}


def _manifest(params: dict[str, str]) -> dict[str, Any]:
    try:
        return StudyStore().manifest(str(params.get("study") or ""))
    except StudyError as exc:
        raise ViewerError(exc.code, str(exc)) from exc


def _field_tiers(record: Mapping[str, Any], fetched_members: list[int]) -> list[str]:
    """The object's tiers: every product tier it has, and only the member
    tiers already fetched (the others are dimmed with their reason from
    ``missing_tier_labels``)."""
    products = record.get("products") or {}
    keys = [key for key, product in _PRODUCTS.items() if product in products]
    if "hr" in products:
        keys.insert(keys.index("hr") + 1, "bhr")
    return keys + [f"member{i}" for i in fetched_members]


def _meta(params: dict[str, str]) -> dict[str, Any]:
    manifest = _manifest(params)
    study_id = str(manifest["id"])
    labels = [str(m.get("label")) for m in (manifest.get("ensemble") or {}).get("members") or []]
    cache = FieldCache()
    records = [f for f in manifest.get("fields") or [] if f.get("state") == "uploaded"]
    objects = []
    for f in records:
        products = f.get("products") or {}
        cached = cache.cached_products(study_id, f["fid"], products)
        core = [name for name in CORE_PRODUCTS if name in products]
        fetched_members = [i for i, label in enumerate(labels)
                           if member_product(label) in cached]
        objects.append({
            "id": f["fid"], "label": f.get("label") or f["fid"], "kind": f.get("kind"),
            "fetched": bool(core) and set(core) <= cached, "bytes": f.get("bytes"),
            "fetched_members": fetched_members,
            "tiers": _field_tiers(f, fetched_members)})
    tiers = [dict(t) for t in _TIERS]
    tiers += [{"key": f"member{i}", "label": f"SR {label}", "hidden": True, "unit": "e-"}
              for i, label in enumerate(labels)]
    return {"count": len(objects), "tiers": tiers, "default_tier": "sr",
            "band_names": list(BAND_NAMES), "study": study_id, "regime": manifest.get("regime"),
            "member_labels": labels, "objects": objects,
            # Why a member tier an object does not list is unavailable (the
            # viewer dims it with this reason; member SRs are fetched one by one).
            "missing_tier_labels": {
                f"member{i}": f"fetch member {member_product(label).removeprefix('member_')} first"
                for i, label in enumerate(labels)}}


def _cube(index: int, tier: str, params: dict[str, str]):
    manifest = _manifest(params)
    study_id = str(manifest["id"])
    records = [f for f in manifest.get("fields") or [] if f.get("state") == "uploaded"]
    if index < 0 or index >= len(records):
        raise ViewerError(404, "index out of range")
    record = records[index]
    fid = str(record["fid"])
    cache = FieldCache()
    products = record.get("products") or {}
    cached = cache.cached_products(study_id, fid, products)
    core = [name for name in CORE_PRODUCTS if name in products]
    if not core or not set(core) <= cached:
        raise ViewerError(404, f"fetch the field first (POST /api/studies/{study_id}/fields/"
                               f"{fid}/fetch): {fid} is stored on holylabs")
    labels = [str(m.get("label")) for m in (manifest.get("ensemble") or {}).get("members") or []]
    if tier.startswith("member") and tier[6:].isdigit():
        i = int(tier[6:])
        if i >= len(labels):
            raise ViewerError(404, "member out of range")
        product, label = member_product(labels[i]), f"SR {labels[i]}"
        number = product.removeprefix("member_")
        if product not in cached:
            raise ViewerError(404, f"fetch member {number} first (POST /api/studies/{study_id}"
                                   f"/fields/{fid}/fetch with products={product}): member "
                                   "SRs are fetched one by one")
    elif tier in _PRODUCTS or tier == "bhr":
        product = _PRODUCTS.get(tier, "hr")
        label = next(t["label"] for t in _TIERS if t["key"] == tier)
    else:
        raise ViewerError(400, "bad tier")
    try:
        cube = cache.load(study_id, fid, product)
        meta = cache.read_json(study_id, fid, "field.json")
    except (FileNotFoundError, OSError, ValueError) as exc:
        raise ViewerError(404, f"{fid} has no {tier} tier") from exc
    cache.touch(study_id, fid, product)
    cube = as_hwc(np.asarray(cube, np.float32), layout="hwc")
    pixscale = (meta.get("pixscale") or {})
    grid = "lr" if tier == "lr" else "sr"
    if tier == "bhr":
        target = meta.get("target") or {}
        cube = blur_target_array(cube, float(target.get("fwhm_arcsec") or 0.0),
                                 pixel_scale_arcsec=float(target.get("pixel_scale_arcsec")
                                                          or pixscale.get("sr")))
    info: dict[str, Any] = {"label": f"{label} · {record.get('label') or fid}",
                            "asinh": float(Config.STRETCH_SCALE_E),
                            "pixscale": float(pixscale.get(grid) or Config.DEFAULT_PIXEL_SCALE),
                            "unit": "arb" if tier == "mask" else "e-"}
    wcs = (meta.get("wcs") or {}).get(grid)
    if wcs:
        info["wcs"] = wcs
    return cube, info


COLLECTION = Collection("study", _meta, _cube)
