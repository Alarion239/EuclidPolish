"""``evaluation``: the LR, SR and HR images of the objects in the evaluation store."""

from __future__ import annotations

import contextlib
import csv
import os
from typing import Any, cast

from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.image.wcs_keywords import scaled_wcs_keywords
from euclid_polish.training.target_blur import blur_target_array
from euclid_polish.web.viewer.collection import Collection, ViewerError
from euclid_polish.web.viewer.display import BAND_NAMES, as_hwc, bhr_fwhm_arcsec, finite_float
from euclid_polish.web.viewer.headers import file_wcs, unit_from_header

_TIER_FILES = {
    "LR": "original_stack.fits",
    "SR": "SR.fits",
    "mean": "mean.fits",
    "HR": "HR.fits",
    "std": "std.fits",
}
#: Chip order of the evaluation tiers (``BHR`` follows ``HR``).
_TIER_ORDER = ["LR", "SR", "mean", "HR", "BHR", "std"]
_TIER_LABELS = {"std": "stdSR", "mean": "Mean of members"}


def _read_eval_manifest(root: str) -> list[dict[str, str]]:
    """Rows of the shared eval store's ``manifest.csv`` (empty when absent)."""
    path = os.path.join(root, "manifest.csv")
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _listed_objects() -> list[dict[str, Any]]:
    """Return manifest objects with their available on-disk tiers and grade."""
    root = os.path.abspath(Config.EVAL_RESULTS_DIR)
    rows = _read_eval_manifest(root)
    objs: list[dict[str, Any]] = []
    for r in rows:
        if str(r.get("ok", "")).lower() != "true":
            continue
        sub = r.get("out_subdir") or r.get("id")
        if not sub:
            continue
        obj_dir = os.path.join(root, sub)
        tiers = [k for k, fn in _TIER_FILES.items()
                 if os.path.isfile(os.path.join(obj_dir, fn))]
        # BHR is persisted by new synthetic evaluations and can be derived from
        # HR for older raw-target results, so it follows every available HR.
        if "HR" in tiers:
            tiers.insert(tiers.index("HR") + 1, "BHR")
        if not tiers:
            continue
        grade = (r.get("grade") or "").strip()
        position = {}
        ra, dec = finite_float(r.get("ra")), finite_float(r.get("dec"))
        if ra is not None and dec is not None:
            position = {"ra": ra, "dec": dec}
        objs.append({
            "subdir": sub,
            "label": (f"{r.get('id', sub)}" + (f" · {grade}" if grade else "")),
            "grade": grade,
            "tiers": tiers,
            **position,
        })
    return objs


def _meta(params: dict[str, str]) -> dict[str, Any]:
    objs = _listed_objects()
    # All tiers seen across the run, ordered LR→SR→mean→HR→BHR→std, for the chip strip.
    seen = {t for o in objs for t in o["tiers"]}
    tiers = [{"key": k, "label": _TIER_LABELS.get(k, k), "unit": "e-"}
             for k in _TIER_ORDER if k in seen]
    default = "SR" if any(t["key"] == "SR" for t in tiers) else (
        tiers[0]["key"] if tiers else "SR")
    return {
        "count": len(objs),
        "tiers": tiers,
        "default_tier": default,
        "band_names": list(BAND_NAMES),
        # The object id is the output subdir — the manifest id may be
        # sanitised into it (catalog_runner._safe_id) — so it matches the
        # /api/evaluation rows' ``viewer_id`` and the ``eval/<subdir>`` refs.
        "objects": [{"id": str(o["subdir"]), "label": o["label"],
                     "grade": o["grade"], "tiers": o["tiers"], "subdir": o["subdir"],
                     **{key: o[key] for key in ("ra", "dec") if key in o}}
                    for o in objs],
    }


def _cube(index: int, tier: str, params: dict[str, str]):
    objs = _listed_objects()
    if index < 0 or index >= len(objs):
        raise ViewerError(404, "index out of range")
    obj = objs[index]
    root = os.path.abspath(Config.EVAL_RESULTS_DIR)
    asinh = float(Config.STRETCH_SCALE_E)
    key = next((k for k in (*_TIER_FILES, "BHR") if k.lower() == tier.lower()), None)
    if key is None or key not in obj["tiers"]:
        raise ViewerError(404, f"{tier} not available for this object")
    # BHR comes from the raw HR: a persisted BHR.fits records the evaluation
    # target, but cannot respond to the viewer slider.
    path = os.path.join(root, obj["subdir"], _TIER_FILES["HR" if key == "BHR" else key])
    with fits.open(path, memmap=False) as hdul:
        primary = cast(fits.PrimaryHDU, hdul[0])
        data = primary.data
        header = primary.header
        with contextlib.suppress(TypeError, ValueError):
            asinh = float(cast(
                str | float, header.get("ASINH", asinh),
            ))
    if data is None:
        raise ViewerError(415, "primary FITS HDU contains no image")
    cube = as_hwc(data, layout="chw")
    if key == "BHR":
        cube = blur_target_array(
            cube, bhr_fwhm_arcsec(params),
            pixel_scale_arcsec=Config.DEFAULT_PIXEL_SCALE,
        )
    is_lr = tier.lower() in {"lr", "original", "original_stack"}
    tier_scale = (Config.VIS_PIXEL_SCALE_ARCSEC if is_lr
                  else Config.DEFAULT_PIXEL_SCALE)
    display_tier = ("BHR (blurred HR)" if key == "BHR"
                    else _TIER_LABELS.get(key, tier))
    return cube, {
            "label": f"{obj['label']} · {display_tier}", "asinh": asinh,
            "pixscale": float(tier_scale),
            "unit": unit_from_header(header, default="e-"),
            **_tier_wcs(os.path.join(root, obj["subdir"]), is_lr=is_lr,
                             synthetic="HR" in obj["tiers"])}


def _tier_wcs(obj_dir: str, *, is_lr: bool, synthetic: bool) -> dict[str, Any]:
    """``{"wcs": …}`` for an eval tier: the LR cutout's WCS, or that WCS ×2
    for every SR-grid tier (SR / mean / std share the SR grid). Synthetic
    objects (they carry an HR truth) have no sky position."""
    if synthetic:
        return {}
    lr = file_wcs(os.path.join(obj_dir, _TIER_FILES["LR"]))
    wcs = lr if is_lr else scaled_wcs_keywords(lr, 2)
    return {"wcs": wcs} if wcs else {}


COLLECTION = Collection("evaluation", _meta, _cube)
