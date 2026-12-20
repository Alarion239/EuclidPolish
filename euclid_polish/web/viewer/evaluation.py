"""``evaluation``: the LR, SR and HR images of the objects in the evaluation store."""

from __future__ import annotations

import contextlib
import csv
import os
from typing import Any

from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.image.wcs_keywords import scaled_wcs_keywords
from euclid_polish.io import fits_values
from euclid_polish.io.tolerant import finite
from euclid_polish.training.target_blur import blur_target_array
from euclid_polish.web.viewer.collection import Collection, Params, Served, ViewerError, item_at
from euclid_polish.web.viewer.display import (
    ASINH_KNEE_E,
    BAND_NAMES,
    BHR_FWHM_PARAM,
    LR_PIXEL_SCALE,
    SR_PIXEL_SCALE,
    as_hwc,
    bhr_fwhm_arcsec,
)
from euclid_polish.web.viewer.headers import file_wcs, unit_from_header

#: The file of each tier. ``mean`` and ``std`` exist only for objects that several networks were run on.
_TIER_FILES = {
    "LR": "original_stack.fits",
    "SR": "SR.fits",
    "mean": "mean.fits",
    "HR": "HR.fits",
    "std": "std.fits",
}
#: The tiers as the viewer lists them. ``BHR`` is made from ``HR``.
_TIER_ORDER = ["LR", "SR", "mean", "HR", "BHR", "std"]
_TIER_LABELS = {"std": "stdSR", "mean": "Mean of members"}


def _store() -> str:
    return os.path.abspath(Config.EVAL_RESULTS_DIR)


def _read_manifest(root: str) -> list[dict[str, str]]:
    """The rows of the store's ``manifest.csv``, none when there is no such file."""
    path = os.path.join(root, "manifest.csv")
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _object_of_row(root: str, row: dict[str, str]) -> dict[str, Any] | None:
    """The viewer object of one manifest row, None when its evaluation failed or left no image."""
    subdir = row.get("out_subdir") or row.get("id")
    if str(row.get("ok", "")).lower() != "true" or not subdir:
        return None
    tiers = [tier for tier, name in _TIER_FILES.items() if os.path.isfile(os.path.join(root, subdir, name))]
    if not tiers:
        return None
    if "HR" in tiers:
        tiers.insert(tiers.index("HR") + 1, "BHR")
    grade = (row.get("grade") or "").strip()
    ra, dec = finite(row.get("ra")), finite(row.get("dec"))
    return {
        # The id is the output folder, which the rows of the Evaluation page name too.
        "id": str(subdir),
        "label": f"{row.get('id', subdir)}" + (f" · {grade}" if grade else ""),
        "grade": grade,
        "tiers": tiers,
        "subdir": subdir,
        **({"ra": ra, "dec": dec} if ra is not None and dec is not None else {}),
    }


def _listed_objects() -> list[dict[str, Any]]:
    root = _store()
    found = (_object_of_row(root, row) for row in _read_manifest(root))
    return [entry for entry in found if entry is not None]


def _meta(_params: Params) -> dict[str, Any]:
    objects = _listed_objects()
    present = {tier for entry in objects for tier in entry["tiers"]}
    keys = [tier for tier in _TIER_ORDER if tier in present]
    return {
        "count": len(objects),
        "tiers": [{"key": key, "label": _TIER_LABELS.get(key, key), "unit": "e-"} for key in keys],
        "default_tier": "SR" if "SR" in keys or not keys else keys[0],
        "band_names": list(BAND_NAMES),
        "objects": objects,
    }


def _cube(index: int, tier: str, params: Params) -> Served:
    entry = item_at(_listed_objects(), index)
    key = next((name for name in _TIER_ORDER if name.lower() == tier.lower()), None)
    if key is None or key not in entry["tiers"]:
        raise ViewerError(404, f"{tier} not available for this object")
    folder = os.path.join(_store(), entry["subdir"])
    # A saved BHR.fits is the target of the evaluation and cannot follow the viewer's slider.
    with fits.open(os.path.join(folder, _TIER_FILES["HR" if key == "BHR" else key]), memmap=False) as hdul:
        primary = fits_values.image_hdu(hdul)
        data, header = primary.data, primary.header
    if data is None:
        raise ViewerError(415, "primary FITS HDU contains no image")
    asinh = ASINH_KNEE_E
    with contextlib.suppress(KeyError, ValueError):
        asinh = fits_values.number(header, "ASINH", ASINH_KNEE_E)
    cube = as_hwc(data, layout="chw")
    label = _TIER_LABELS.get(key, tier)
    if key == "BHR":
        cube = blur_target_array(cube, bhr_fwhm_arcsec(params), pixel_scale_arcsec=SR_PIXEL_SCALE)
        label = "BHR (blurred HR)"
    return cube, {
        "label": f"{entry['label']} · {label}",
        "asinh": asinh,
        "pixscale": LR_PIXEL_SCALE if key == "LR" else SR_PIXEL_SCALE,
        "unit": unit_from_header(header, default="e-"),
        **_tier_wcs(folder, is_lr=key == "LR", synthetic="HR" in entry["tiers"]),
    }


def _tier_wcs(folder: str, *, is_lr: bool, synthetic: bool) -> dict[str, Any]:
    """``{"wcs": …}`` of a tier: that of the LR cutout, magnified ×2 for the SR grid.

    Empty for a synthetic object, which has an HR truth and no position on the sky."""
    if synthetic:
        return {}
    lr = file_wcs(os.path.join(folder, _TIER_FILES["LR"]))
    wcs = lr if is_lr else scaled_wcs_keywords(lr, 2)
    return {"wcs": wcs} if wcs else {}


COLLECTION = Collection("evaluation", _meta, _cube, saved_params=frozenset({BHR_FWHM_PARAM}))
