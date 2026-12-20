"""``sky``: the synthetic records of one split, and the SRs made from them."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.training.target_blur import blur_target_array
from euclid_polish.web.helpers import sky_records
from euclid_polish.web.helpers.paths import _sky_records_local_dir
from euclid_polish.web.helpers.status import _record_count
from euclid_polish.web.viewer.collection import Collection, Params, Served, ViewerError
from euclid_polish.web.viewer.display import (
    ASINH_KNEE_E,
    BAND_NAMES,
    BHR_FWHM_PARAM,
    SR_PIXEL_SCALE,
    as_hwc,
    bhr_fwhm_arcsec,
)

#: The tiers that are record files. The clean one holds no stars and is never offered in place of HR.
_RECORD_TIERS = [
    {"key": "dirty", "label": "LR", "unit": "e-",
     "hint": "the dirty synthetic Euclid image the model receives (0.1″, detector noise, warped PSFs)"},
    {"key": "hr", "label": "HR", "unit": "e-",
     "hint": "the truth at 0.05″, drawn at the LR's surface brightness so both read alike"},
    {"key": "clean", "label": "Clean (starless)", "unit": "e-",
     "hint": "the starless target: the HR truth without its stars"},
]
_BHR_TIER = {
    "key": "bhr", "label": "BHR (blurred HR)", "unit": "e-",
    "hint": "the HR truth convolved with the Gaussian target PSF (Target PSF FWHM, "
            f"{Config.TARGET_PSF_FWHM_ARCSEC:g}″ by default): the SR supervision target",
}
_SR_TIER = {
    "key": "sr", "label": "SR", "unit": "e-",
    "hint": "the production model's SR of the record (generated in Synthetic › Records)",
}
_CUBE_LABELS = {"dirty": "LR", "hr": "HR", "bhr": "BHR (blurred HR)", "clean": "clean (starless)"}


def _subset(params: Params) -> str:
    """The split of the request; the test split, which Synthetic › Records syncs, when it names none."""
    subset = (params.get("subset") or "test").strip()
    if subset not in sky_records.SUBSETS:
        raise ViewerError(400, f"subset must be {'|'.join(sky_records.SUBSETS)}")
    return subset


def _meta(params: Params) -> dict[str, Any]:
    subset = _subset(params)
    records_dir = _sky_records_local_dir()
    tiers: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for tier in _RECORD_TIERS:
        name = f"{tier['key']}_{subset}"
        if not os.path.exists(tfrecord_path(records_dir, name)):
            continue
        tiers.append(dict(tier))
        counts[tier["key"]] = _record_count(name, records_dir) or 0
        if tier["key"] == "hr":
            tiers.append(dict(_BHR_TIER))
            counts["bhr"] = counts["hr"]
    count = max(counts.values(), default=0)
    # A split of training records may hold only the clean tier.
    default = "dirty" if "dirty" in counts or not tiers else tiers[0]["key"]
    sr_count = sky_records.sr_count(subset)
    if sr_count:
        tiers.append(dict(_SR_TIER))
        counts["sr"] = sr_count
    return {
        "count": count,
        "tiers": tiers,
        "default_tier": default,
        "band_names": list(BAND_NAMES),
        "tier_counts": counts,
        # A synthetic scene has no position on the sky: its id is its place in the split.
        "objects": [{"id": f"{subset}:{index}", "label": f"{subset} · idx {index}"}
                    for index in range(count)],
    }


def _sr_cube(index: int, subset: str) -> Served:
    path = sky_records.sr_path(subset, index)
    if not os.path.isfile(path):
        raise ViewerError(404, "SR not generated for this record")
    return as_hwc(np.load(path), layout="hwc"), {
        "label": f"SR · {subset} · idx {index}",
        "asinh": ASINH_KNEE_E,
        "pixscale": SR_PIXEL_SCALE,
        "unit": "e-",
    }


def _cube(index: int, tier: str, params: Params) -> Served:
    subset = _subset(params)
    if tier == "sr":
        return _sr_cube(index, subset)
    if tier not in _CUBE_LABELS:
        raise ViewerError(400, "bad tier")
    name = f"{'hr' if tier == 'bhr' else tier}_{subset}"
    path = tfrecord_path(_sky_records_local_dir(), name)
    if not os.path.exists(path):
        raise ViewerError(404, f"{name} records not synced")
    try:
        record = sky_records.read_record(path, index)
    except IndexError as exc:
        raise ViewerError(404, "index out of range") from exc
    except (OSError, ValueError) as exc:
        raise ViewerError(415, f"unreadable record {index} of {name}: {exc}") from exc
    cube = as_hwc(record.data, layout="hwc")
    if tier == "bhr":
        cube = blur_target_array(cube, bhr_fwhm_arcsec(params), pixel_scale_arcsec=record.pixel_scale_arcsec)
    return cube, {
        "label": f"{_CUBE_LABELS[tier]} · {subset} · idx {record.index}",
        "asinh": ASINH_KNEE_E,
        "pixscale": float(record.pixel_scale_arcsec),
        "unit": "e-",
    }


COLLECTION = Collection("sky", _meta, _cube, saved_params=frozenset({"subset", BHR_FWHM_PARAM}))
