"""``study``: the fields attached to a model study.

``?study=<id>`` names the study. The cubes of a field are served once "Fetch field" has copied it from
holylabs into the local cache; before that a cube is a 404 that says so, because the viewer never starts a
fetch. A study keeps the SR that was production when it was made (``sr``), the mean of its networks and the
SR of each of them (``member<i>``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from euclid_polish.training.target_blur import blur_target_array
from euclid_polish_lab.studies.cache import CORE_PRODUCTS, FieldCache, member_product
from euclid_polish_lab.studies.store import StudyError, StudyStore
from euclid_polish_lab.web.viewer.collection import Collection, Params, Served, ViewerError, item_at
from euclid_polish_lab.web.viewer.display import ASINH_KNEE_E, BAND_NAMES, SR_PIXEL_SCALE, as_hwc

_TIERS = [
    {"key": "lr", "label": "LR", "unit": "e-"},
    {"key": "sr", "label": "SR · production gate", "unit": "e-"},
    {"key": "mean", "label": "Mean of members", "unit": "e-"},
    {"key": "hr", "label": "HR", "unit": "e-"},
    {"key": "bhr", "label": "BHR (blurred HR)", "unit": "e-"},
    {"key": "mask", "label": "Blackout holes", "unit": "arb"},
]
_TIER_LABELS = {tier["key"]: tier["label"] for tier in _TIERS}
#: The stored product that each tier shows.
_PRODUCTS = {"lr": "lr", "sr": "gate", "mean": "mean", "hr": "hr", "bhr": "hr", "mask": "mask"}


def _manifest(params: Params) -> dict[str, Any]:
    try:
        return StudyStore().manifest(str(params.get("study") or ""))
    except StudyError as exc:
        raise ViewerError(exc.code, str(exc)) from exc


def _member_labels(manifest: Mapping[str, Any]) -> list[str]:
    return [str(member.get("label")) for member in (manifest.get("ensemble") or {}).get("members") or []]


def _uploaded_fields(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [record for record in manifest.get("fields") or [] if record.get("state") == "uploaded"]


def _is_fetched(products: Mapping[str, Any], cached: set[str]) -> bool:
    core = {name for name in CORE_PRODUCTS if name in products}
    return bool(core) and core <= cached


def _field_object(record: Mapping[str, Any], cached: set[str], member_labels: list[str]) -> dict[str, Any]:
    products = record.get("products") or {}
    fetched_members = [i for i, label in enumerate(member_labels) if member_product(label) in cached]
    return {
        "id": record["fid"],
        "label": record.get("label") or record["fid"],
        "kind": record.get("kind"),
        "fetched": _is_fetched(products, cached),
        "bytes": record.get("bytes"),
        "fetched_members": fetched_members,
        "tiers": [*(key for key, product in _PRODUCTS.items() if product in products),
                  *(f"member{i}" for i in fetched_members)],
    }


def _meta(params: Params) -> dict[str, Any]:
    manifest = _manifest(params)
    study_id = str(manifest["id"])
    labels = _member_labels(manifest)
    cache = FieldCache()
    objects = [_field_object(
        record, cache.cached_products(study_id, record["fid"], record.get("products") or {}), labels)
        for record in _uploaded_fields(manifest)]
    return {
        "count": len(objects),
        "tiers": [*(dict(tier) for tier in _TIERS),
                  *({"key": f"member{i}", "label": f"SR {label}", "hidden": True, "unit": "e-"}
                    for i, label in enumerate(labels))],
        "default_tier": "sr",
        "band_names": list(BAND_NAMES),
        "study": study_id,
        "regime": manifest.get("regime"),
        "member_labels": labels,
        "objects": objects,
        # Why an object lacks the tier of a member: their SRs are fetched one by one.
        "missing_tier_labels": {f"member{i}": f"fetch member {_member_number(label)} first"
                                for i, label in enumerate(labels)},
    }


def _member_number(label: str) -> str:
    return member_product(label).removeprefix("member_")


def _tier_product(tier: str, member_labels: list[str]) -> tuple[str, str]:
    """``(stored product, label)`` of a tier."""
    if tier in _PRODUCTS:
        return _PRODUCTS[tier], _TIER_LABELS[tier]
    if not (tier.startswith("member") and tier[6:].isdigit()):
        raise ViewerError(400, "bad tier")
    member = item_at(member_labels, int(tier[6:]), "member out of range")
    return member_product(member), f"SR {member}"


def _cube(index: int, tier: str, params: Params) -> Served:
    manifest = _manifest(params)
    study_id = str(manifest["id"])
    record = item_at(_uploaded_fields(manifest), index)
    fid = str(record["fid"])
    products = record.get("products") or {}
    cache = FieldCache()
    cached = cache.cached_products(study_id, fid, products)
    fetch_address = f"POST /api/studies/{study_id}/fields/{fid}/fetch"
    if not _is_fetched(products, cached):
        raise ViewerError(404, f"fetch the field first ({fetch_address}): {fid} is stored on holylabs")
    member_labels = _member_labels(manifest)
    product, label = _tier_product(tier, member_labels)
    if tier.startswith("member") and product not in cached:
        raise ViewerError(404, f"fetch member {product.removeprefix('member_')} first ({fetch_address} with "
                               f"products={product}): member SRs are fetched one by one")
    try:
        cube = as_hwc(cache.load(study_id, fid, product), layout="hwc")
        meta = cache.read_json(study_id, fid, "field.json")
    except (FileNotFoundError, OSError, ValueError) as exc:
        raise ViewerError(404, f"{fid} has no {tier} tier") from exc
    cache.touch(study_id, fid, product)
    grid = "lr" if tier == "lr" else "sr"
    pixel_scales = meta.get("pixscale") or {}
    if tier == "bhr":
        target = meta.get("target") or {}
        hr_scale = target.get("pixel_scale_arcsec") or pixel_scales.get("sr")
        if not hr_scale:
            raise ViewerError(415, f"{fid} has no pixel scale of its HR on record, so HR cannot be blurred")
        cube = blur_target_array(cube, float(target.get("fwhm_arcsec") or 0.0),
                                 pixel_scale_arcsec=float(hr_scale))
    wcs = (meta.get("wcs") or {}).get(grid)
    return cube, {
        "label": f"{label} · {record.get('label') or fid}",
        "asinh": ASINH_KNEE_E,
        "pixscale": float(pixel_scales.get(grid) or SR_PIXEL_SCALE),
        "unit": "arb" if tier == "mask" else "e-",
        **({"wcs": wcs} if wcs else {}),
    }


COLLECTION = Collection("study", _meta, _cube)
