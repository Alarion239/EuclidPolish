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
from euclid_polish.web.helpers.status import (
    _record_count,
)
from euclid_polish.web.viewer.collection import Collection, ViewerError
from euclid_polish.web.viewer.display import BAND_NAMES, as_hwc, bhr_fwhm_arcsec

# Tiers offered for sky records: LR (the dirty record), raw HR (the starfull
# scene), BHR (that scene with the target PSF), the clean record (the
# deliberately STARLESS scene — its own tier, never substituted for HR) and SR
# (model output, generated on demand in Models › Images — offered only once
# at least one SR cube exists). Records are read by position through the
# header-scanned offset index (sky_records.read_record): O(1) per cube.
_RECORD_TIERS = [
    {"key": "dirty", "label": "LR", "unit": "e-",
     "hint": "the dirty synthetic Euclid image the model receives (0.1″, detector noise, warped PSFs)"},
    {"key": "hr", "label": "HR", "unit": "e-",
     "hint": "the truth at 0.05″, drawn at the LR's surface brightness so both read alike"},
    {"key": "clean", "label": "Clean (starless)", "unit": "e-",
     "hint": "the starless target: the HR truth without its stars"},
]
_BHR_HINT = (
    "the HR truth convolved with the Gaussian target PSF (Target PSF FWHM, "
    f"{Config.TARGET_PSF_FWHM_ARCSEC:g}″ by default): the SR supervision target"
)
_SR_HINT = "the production model's SR of the record (generated in Models › Images)"


def _subset(params: dict[str, str]) -> str:
    # Default to the held-out test split — the eval set the Synthetic › Records
    # sync pulls.
    subset = (params.get("subset") or "test").strip()
    if subset not in sky_records.SUBSETS:
        raise ViewerError(400, f"subset must be {'|'.join(sky_records.SUBSETS)}")
    return subset


def _meta(params: dict[str, str]) -> dict[str, Any]:
    subset = _subset(params)
    records_dir = _sky_records_local_dir()
    tiers: list[dict[str, Any]] = [
        dict(t) for t in _RECORD_TIERS
        if os.path.exists(tfrecord_path(records_dir, f"{t['key']}_{subset}"))
    ]
    counts = {t["key"]: (_record_count(f"{t['key']}_{subset}", records_dir) or 0)
              for t in tiers}
    if "hr" in counts:
        hr_position = next(i for i, tier in enumerate(tiers)
                           if tier["key"] == "hr")
        tiers.insert(hr_position + 1, {
            "key": "bhr", "label": "BHR (blurred HR)", "unit": "e-", "hint": _BHR_HINT,
        })
        counts["bhr"] = counts["hr"]
    count = max(counts.values()) if counts else 0
    # The SR tier exists once the production model ran over the split
    # (Models › Images: "Generate SR over local records"); before that the
    # records viewer shows only the records themselves.
    n_sr = sky_records.sr_count(subset)
    if n_sr:
        tiers.append({"key": "sr", "label": "SR", "unit": "e-", "hint": _SR_HINT})
        counts["sr"] = n_sr
    # An on-the-fly train split is clean-only (no dirty/hr): show what exists.
    default = "dirty" if any(t["key"] == "dirty" for t in tiers) else (
        tiers[0]["key"] if tiers and tiers[0]["key"] != "sr" else "dirty")
    return {
        "count": count,
        "tiers": tiers,
        "default_tier": default,
        "band_names": list(BAND_NAMES),
        "tier_counts": counts,
        # Synthetic scenes: positional ids within the split, no sky position.
        "objects": [{"id": f"{subset}:{index}", "label": f"{subset} · idx {index}"}
                    for index in range(count)],
    }


def _cube(index: int, tier: str, params: dict[str, str]):
    subset = _subset(params)
    if tier == "sr":
        path = sky_records.sr_path(subset, index)
        if not os.path.isfile(path):
            raise ViewerError(404, "SR not generated for this record")
        cube = as_hwc(np.load(path), layout="hwc")
        return cube, {
            "label": f"SR · {subset} · idx {index}",
            "asinh": float(Config.STRETCH_SCALE_E),
            "pixscale": float(Config.DEFAULT_PIXEL_SCALE),
            "unit": "e-",
        }
    if tier not in ("dirty", "hr", "bhr", "clean"):
        raise ViewerError(400, "bad tier")
    record_kind = "hr" if tier == "bhr" else tier
    path = tfrecord_path(_sky_records_local_dir(), f"{record_kind}_{subset}")
    if not os.path.exists(path):
        raise ViewerError(404, f"{record_kind}_{subset} records not synced")
    try:
        rec = sky_records.read_record(path, index)
    except IndexError as exc:
        raise ViewerError(404, "index out of range") from exc
    except (OSError, ValueError) as exc:
        raise ViewerError(415, f"unreadable record {index} of {record_kind}_{subset}: {exc}") from exc
    cube = as_hwc(rec.data, layout="hwc")
    if tier == "bhr":
        cube = blur_target_array(
            cube, bhr_fwhm_arcsec(params),
            pixel_scale_arcsec=rec.pixel_scale_arcsec,
        )
    label = {"bhr": "BHR (blurred HR)", "dirty": "LR", "hr": "HR",
             "clean": "clean (starless)"}.get(tier, tier)
    info = {
        "label": f"{label} · {subset} · idx {rec.index}",
        "asinh": float(Config.STRETCH_SCALE_E),
        "pixscale": float(getattr(rec, "pixel_scale_arcsec", 0.0) or 0.0),
        "unit": "e-",
    }
    return cube, info


COLLECTION = Collection("sky", _meta, _cube)
