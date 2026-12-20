"""Collection registry feeding the unified client-side cutout viewer.

The viewer renders raw N-band float cubes in the browser. This module is the
server side of that contract (C6 in the web-console plan): it abstracts every
heterogeneous data source behind one tiny interface so the ``/viewer`` routes
don't care where pixels come from.

A *collection* is a named source of indexable cutouts. Each registered
collection provides:

* ``meta(params) -> dict`` — ``count``, ``tiers`` (``[{key, label, unit?,
  hidden?, disabled?}]``), ``default_tier``, ``band_names`` and ``objects``
  (per index: a stable ``id``, ``label``, ``ra``/``dec`` in degrees when the
  object is on the sky, and the tiers available for it when they differ).
* ``cube(index, tier, params) -> (ndarray (H, W, C) float32, info)`` where
  ``info`` carries ``label``, ``asinh``, ``pixscale`` and, when known,
  ``unit`` (``"e-"``, ``"MJy/sr"``, ``"ADU/s"``, ``"arb"``) and ``wcs`` (the
  compact celestial WCS keywords of *that tier's* pixel grid, FITS 1-based,
  axis 1 = column; see :func:`celestial_wcs_keywords`).

==================  ================================  ============================
collection          tiers                             source
==================  ================================  ============================
``sky``             dirty (LR), hr, bhr, clean, sr    synthetic TFRecords
``cutouts``         real                              real star cutouts (FITS)
``evaluation``      LR, SR, HR, BHR, mean, std        eval-store object FITS
``archive-fields``  lr                                multipoint archive FITS
``real-field``      lr, sr, members, …                cached 100-tile real field
``jwst-euclid``     lr, sr, jwst, jwst_blur           saved JWST × Euclid pairs
``nexus-field``     lr, sr, jwst, jwst_blur           NEXUS tiled field
``psfs``            VIS / Y_E / J_E / H_E             cached FASRC ePSF clusters
``real``            lr, jwst, m:<spec>                any real tile (``source``;
                                                      ``models`` = spec list)
``fits``            h<hdu>, b:<prefix>                any inspectable FITS file
                                                      (``path``, ``hdu``, …)
``study``           lr, sr (gate), mean, hr, bhr,     a model study's attached
                    mask, members                     fields (fetched cache)
==================  ================================  ============================

Band order is always ``Config.LR_INPUT_BAND_NAMES = (VIS, Y_E, J_E, H_E)``.
SR grids are 2× the LR grid: their WCS is the LR WCS magnified ×2
(``CD/2``, ``CRPIX → 2·CRPIX − 0.5``), see :func:`scaled_wcs_keywords`.
"""
from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import re
import warnings
from collections import OrderedDict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter
from werkzeug.exceptions import HTTPException

from euclid_polish.config import Config
from euclid_polish.eval.real_tiles import archive_fields, cached_fields, listing, tile_entry, tile_results
from euclid_polish.eval.stored_models import model_list, model_specs, output_store
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.image.wcs_keywords import (
    celestial_wcs_keywords,
    scaled_wcs_keywords,
    shifted_wcs_keywords,
)
from euclid_polish.photometry import adu_per_s_to_electrons_factor, mjy_per_sr_to_electrons_factor
from euclid_polish.psf.core import PSF
from euclid_polish.studies.cache import CORE_PRODUCTS, FieldCache, member_product
from euclid_polish.studies.store import StudyError, StudyStore
from euclid_polish.training.target_blur import (
    blur_target_array,
    validate_target_fwhm_arcsec,
)
from euclid_polish.web import job_config
from euclid_polish.web.helpers import (
    fits_inspect,
    jwst_euclid,
    sky_records,
)
from euclid_polish.web.helpers.paths import (
    _resolve_inspectable_fits,
    _safe_relpath,
    _sky_records_local_dir,
)
from euclid_polish.web.helpers.status import (
    _cached_fasrc_psf_dir,
    _cached_psf_clusters_json,
    _cached_valid_4band_star_objects,
    _cached_valid_4band_stars,
    _ensure_local_star_cutout,
    _record_count,
)

#: Band names + channel order shared by every collection.
BAND_NAMES: tuple[str, ...] = tuple(Config.LR_INPUT_BAND_NAMES)
BHR_FWHM_PARAM = "bhr_fwhm_arcsec"
BHR_FWHM_MAX_ARCSEC = float(Config.TARGET_PSF_FWHM_MAX_ARCSEC)


def _image_hdu(
    hdu: object,
) -> fits.PrimaryHDU | fits.ImageHDU | fits.CompImageHDU | None:
    """Narrow one heterogeneous HDUList member to an image HDU."""
    if isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
        return hdu
    return None


def _bhr_fwhm_arcsec(
    params: Mapping[str, str],
    default: float = Config.TARGET_PSF_FWHM_ARCSEC,
) -> float:
    """Validated viewer-controlled target-preview FWHM."""
    raw = params.get(BHR_FWHM_PARAM)
    try:
        fwhm = validate_target_fwhm_arcsec(
            default if raw is None else float(raw),
        )
    except (TypeError, ValueError) as exc:
        raise ViewerError(400, f"invalid {BHR_FWHM_PARAM}") from exc
    if fwhm > BHR_FWHM_MAX_ARCSEC:
        raise ViewerError(
            400,
            f"{BHR_FWHM_PARAM} must be <= {BHR_FWHM_MAX_ARCSEC:g}",
        )
    return fwhm


def receptive_field_constants() -> list[dict[str, Any]]:
    """Return the WDSR model receptive fields used by the shared viewer.

    The main WDSR path has a 3-pixel entry convolution, one 3-pixel
    convolution per residual block, and a 3-pixel reconstruction convolution.
    The two same-padded sides of each convolution add two input pixels to the
    receptive-field side, hence ``2 * blocks + 5``.  Store the angular side as
    well as the LR-pixel side so the client can keep the annotation stable
    while changing between LR/SR/HR tiles.
    """
    fields = []
    for blocks in (8, 16, 32):
        pixels = 2 * blocks + 5
        fields.append({
            "label": f"{blocks}b",
            "blocks": blocks,
            "pixels": pixels,
            "angular_side_arcsec": pixels * float(Config.VIS_PIXEL_SCALE_ARCSEC),
        })
    return fields


class ViewerError(Exception):
    """Raised by a collection loader; ``code`` maps to an HTTP status."""

    def __init__(self, code: int, message: str = ""):
        super().__init__(message or f"viewer error {code}")
        self.code = code


def color_constants() -> dict[str, Any]:
    """The per-band calibration constants the JS renderer needs.

    Sent once with every ``meta`` response so the browser-side colour math
    (AB-flux normalisation, solar balance, Planckian-locus temperature fit)
    is computed from the exact same numbers as ``visualization/color.py``.
    """
    bands = {}
    for name in BAND_NAMES:
        b = Config.get_band(name)
        bands[name] = {
            "t_total_s": float(b.t_total_s),
            "zeropoint_ab": float(b.zeropoint_ab_e_per_s),
            # Stack zeropoint (AB mag of 1 e⁻ over the full integration) —
            # precomputed server-side so the JS magnitude readout consumes the
            # SAME BandConfig.sim_zeropoint_e anchor as all Python photometry
            # instead of re-deriving it from zeropoint_ab + t_total.
            "zeropoint_ab_e_total": float(b.sim_zeropoint_e),
            "solar_ab_mag": float(Config.Color.SOLAR_AB_MAG[name]),
            "pivot_um": float(Config.Color.PIVOT_WAVELENGTH_UM[name]),
            "asinh_scale_e": float(b.asinh_stretch_scale_e),
            # e⁻ over the stack per 1 MJy/sr, per arcsec² of pixel area: a
            # pixel of side p collects this × p² (the JWST f_ν scale).
            "e_per_mjy_sr_arcsec2": mjy_per_sr_to_electrons_factor(b, 1.0),
        }
    return {
        "band_names": list(BAND_NAMES),
        "bands": bands,
        "rgb_scheme": list(Config.Color.RGB_SCHEMES["vis_nisp"]),  # [H_E,J_E,VIS]
        "default_asinh": float(Config.STRETCH_SCALE_E),
        # Reference pixel of the f_ν scale when no Euclid e⁻ frame is shown.
        "lr_pixscale": float(Config.VIS_PIXEL_SCALE_ARCSEC),
    }


def _as_hwc(arr: np.ndarray, *, layout: str = "auto") -> np.ndarray:
    """Normalise a FITS/record array to ``(H, W, C)`` float32.

    ``layout="chw"`` is the FITS cube convention (the band axis is NAXIS3,
    i.e. numpy axis 0) and ``"hwc"`` the record / ``.npy`` one; ``"auto"``
    treats a leading axis strictly shorter than both others as channel-first.
    Channel counts above four (multi-knee heads: ``(24, H, W)``) are kept,
    never misread as an image row. ``(H, W)`` becomes one channel.
    """
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        return a[..., None]
    if a.ndim != 3:
        raise ViewerError(415, f"expected 2-D/3-D array, got {a.shape}")
    if layout == "chw" or (
            layout == "auto" and a.shape[0] < a.shape[1] and a.shape[0] < a.shape[2]):
        return np.moveaxis(a, 0, -1)
    return a


# ---------------------------------------------------------------------------
# Celestial WCS + units (contract C6)
# ---------------------------------------------------------------------------

def _world_centre(keywords: Mapping[str, Any] | None, height: int,
                  width: int) -> tuple[float, float] | None:
    """``(ra, dec)`` of an image's centre under ``keywords``."""
    if keywords is None:
        return None
    try:
        wcs = WCS(fits.Header(dict(keywords)))
        ra, dec = wcs.pixel_to_world_values((width - 1) / 2.0, (height - 1) / 2.0)
    except Exception:  # noqa: BLE001
        return None
    ra, dec = float(ra) % 360.0, float(dec)
    return (ra, dec) if math.isfinite(ra) and math.isfinite(dec) else None


_UNIT_ALIASES = {
    "electron": "e-", "electrons": "e-", "e-": "e-", "e": "e-",
    "electron/pixel": "e-", "electrons/pixel": "e-", "e-/pixel": "e-",
    "mjy/sr": "MJy/sr", "mjysr-1": "MJy/sr", "mjy.sr-1": "MJy/sr",
    "adu/s": "ADU/s", "adu/sec": "ADU/s", "count/s": "ADU/s", "counts/s": "ADU/s",
}


def unit_from_header(header: Mapping[str, Any] | None, default: str = "arb") -> str:
    """The viewer unit of a FITS ``BUNIT`` (``e-``, ``MJy/sr``, ``ADU/s``)."""
    raw = "".join(str((header or {}).get("BUNIT") or "").strip().lower().split())
    return _UNIT_ALIASES.get(raw, default)


_HEADER_CACHE: OrderedDict[tuple[str, int, int], fits.Header | None] = OrderedDict()
_HEADER_CACHE_MAX = 256


def _fits_header(path: str | os.PathLike[str], hdu: int = 0) -> fits.Header | None:
    """One HDU's header without reading pixels (cached by path + mtime)."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    key = (os.fspath(path), int(stat.st_mtime_ns), int(hdu))
    if key in _HEADER_CACHE:
        _HEADER_CACHE.move_to_end(key)
        return _HEADER_CACHE[key]
    try:
        header: fits.Header | None = fits.getheader(path, hdu)
    except (OSError, IndexError, KeyError):
        header = None
    _HEADER_CACHE[key] = header
    if len(_HEADER_CACHE) > _HEADER_CACHE_MAX:
        _HEADER_CACHE.popitem(last=False)
    return header


_FILE_WCS_CACHE: OrderedDict[tuple[str, int, int], dict[str, Any] | None] = OrderedDict()


def _file_wcs(path: str | os.PathLike[str], hdu: int = 0) -> dict[str, Any] | None:
    """Compact WCS of one FITS HDU (cached by path + mtime; ``None`` if none)."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    key = (os.fspath(path), int(stat.st_mtime_ns), int(hdu))
    if key not in _FILE_WCS_CACHE:
        _FILE_WCS_CACHE[key] = celestial_wcs_keywords(_fits_header(path, hdu))
        if len(_FILE_WCS_CACHE) > _HEADER_CACHE_MAX:
            _FILE_WCS_CACHE.popitem(last=False)
    else:
        _FILE_WCS_CACHE.move_to_end(key)
    keywords = _FILE_WCS_CACHE[key]
    return dict(keywords) if keywords is not None else None


# ---------------------------------------------------------------------------
# sky — multi-band TFRecords (FASRC-synced cache)
# ---------------------------------------------------------------------------

# Tiers offered for sky records: LR (the dirty record), raw HR (the starfull
# scene), BHR (that scene with the target PSF), the clean record (the
# deliberately STARLESS scene — its own tier, never substituted for HR) and SR
# (model output, generated on demand in Models › Images — offered only once
# at least one SR cube exists). Records are read by position through the
# header-scanned offset index (sky_records.read_record): O(1) per cube.
_SKY_RECORD_TIERS = [
    {"key": "dirty", "label": "LR", "unit": "e-",
     "hint": "the dirty synthetic Euclid image the model receives (0.1″, detector noise, warped PSFs)"},
    {"key": "hr", "label": "HR", "unit": "e-",
     "hint": "the truth at 0.05″, drawn at the LR's surface brightness so both read alike"},
    {"key": "clean", "label": "Clean (starless)", "unit": "e-",
     "hint": "the starless target: the HR truth without its stars"},
]
_SKY_BHR_HINT = (
    "the HR truth convolved with the Gaussian target PSF (Target PSF FWHM, "
    f"{Config.TARGET_PSF_FWHM_ARCSEC:g}″ by default): the SR supervision target"
)
_SKY_SR_HINT = "the production model's SR of the record (generated in Models › Images)"


def _sky_subset(params: dict[str, str]) -> str:
    # Default to the held-out test split — the eval set the Synthetic › Records
    # sync pulls.
    subset = (params.get("subset") or "test").strip()
    if subset not in sky_records.SUBSETS:
        raise ViewerError(400, f"subset must be {'|'.join(sky_records.SUBSETS)}")
    return subset


def _sky_meta(params: dict[str, str]) -> dict[str, Any]:
    subset = _sky_subset(params)
    records_dir = _sky_records_local_dir()
    tiers: list[dict[str, Any]] = [
        dict(t) for t in _SKY_RECORD_TIERS
        if os.path.exists(tfrecord_path(records_dir, f"{t['key']}_{subset}"))
    ]
    counts = {t["key"]: (_record_count(f"{t['key']}_{subset}", records_dir) or 0)
              for t in tiers}
    if "hr" in counts:
        hr_position = next(i for i, tier in enumerate(tiers)
                           if tier["key"] == "hr")
        tiers.insert(hr_position + 1, {
            "key": "bhr", "label": "BHR (blurred HR)", "unit": "e-", "hint": _SKY_BHR_HINT,
        })
        counts["bhr"] = counts["hr"]
    count = max(counts.values()) if counts else 0
    # The SR tier exists once the production model ran over the split
    # (Models › Images: "Generate SR over local records"); before that the
    # records viewer shows only the records themselves.
    n_sr = sky_records.sr_count(subset)
    if n_sr:
        tiers.append({"key": "sr", "label": "SR", "unit": "e-", "hint": _SKY_SR_HINT})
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


def _sky_cube(index: int, tier: str, params: dict[str, str]):
    subset = _sky_subset(params)
    if tier == "sr":
        path = sky_records.sr_path(subset, index)
        if not os.path.isfile(path):
            raise ViewerError(404, "SR not generated for this record")
        cube = _as_hwc(np.load(path), layout="hwc")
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
    cube = _as_hwc(rec.data, layout="hwc")
    if tier == "bhr":
        cube = blur_target_array(
            cube, _bhr_fwhm_arcsec(params),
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


# ---------------------------------------------------------------------------
# cutouts — real Euclid stars valid in all 4 bands (per-band FITS, stacked)
# ---------------------------------------------------------------------------

def _cutouts_meta(params: dict[str, str]) -> dict[str, Any]:
    # The synchronised FASRC-mirror catalogue only (no SSH; works offline).
    _size, stars = _cached_valid_4band_star_objects()
    objects = []
    for star in stars:
        ra, dec = _finite_float(star.ra), _finite_float(star.dec)
        mag = _finite_float(star.magnitude)
        objects.append({
            "id": str(int(star.id)),
            "label": f"star {int(star.id)}" + (f" · VIS {mag:.2f}" if mag is not None else ""),
            **({"ra": ra, "dec": dec} if ra is not None and dec is not None else {}),
            **({"mag": round(mag, 4)} if mag is not None else {}),
        })
    return {
        "count": len(objects),
        # Archive cutouts are ADU/s (MAGZERO in the header): served in
        # electrons over each band's stack, like every other collection.
        "tiers": [{"key": "real", "label": "Euclid", "unit": "e-"}],
        "default_tier": "real",
        "band_names": list(BAND_NAMES),
        "objects": objects,
    }


def _read_fits_plane(path: str) -> tuple[np.ndarray, fits.Header]:
    """The first 2-D image plane of a FITS file and its HDU's header."""
    with fits.open(path, memmap=False) as hdul:
        for raw_hdu in hdul:
            hdu = _image_hdu(raw_hdu)
            if hdu is not None and hdu.data is not None and hdu.data.ndim == 2:
                return np.asarray(hdu.data, dtype=np.float32), hdu.header.copy()
    raise ViewerError(415, "no 2-D plane in FITS")


def _magzero_electron_factor(header: Mapping[str, Any], band: str) -> float | None:
    """e⁻ (over ``band``'s stack) per ADU/s of an archive cutout: its
    ``MAGZERO`` card; None when the card is missing or not a number."""
    try:
        magzero = float(cast(str | float, header.get("MAGZERO")))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(magzero):
        return None
    return adu_per_s_to_electrons_factor(magzero, Config.get_band(band))


def _cutouts_cube(index: int, tier: str, params: dict[str, str]):
    size, ids = _cached_valid_4band_stars()
    if not ids or size is None:
        raise ViewerError(404, "no valid-in-4-bands stars in the synchronised catalogue")
    if index < 0 or index >= len(ids):
        raise ViewerError(404, "index out of range")
    sid = ids[index]
    planes: list[np.ndarray] = []
    factors: list[float | None] = []
    vis_header = None
    for band in BAND_NAMES:
        path = _ensure_local_star_cutout(band, sid, size)
        if not path:
            raise ViewerError(404, f"{band} cutout unavailable")
        plane, header = _read_fits_plane(path)
        vis_header = vis_header if vis_header is not None else header
        planes.append(plane)
        factors.append(_magzero_electron_factor(header, band))
    shapes = {p.shape for p in planes}
    if len(shapes) != 1:
        raise ViewerError(415, f"band cutouts disagree in shape: {shapes}")
    label = f"star {sid} · {size}px"
    if all(f is not None for f in factors):
        # ADU/s → electrons over each band's stack (MAGZERO): the console's
        # absolute e⁻ transfer shows the star as it shows every other image.
        cube = np.stack([p * np.float32(f) for p, f in zip(planes, factors, strict=True)], axis=-1)
        unit, label = "e-", f"{label} · e- via MAGZERO"
    else:
        cube = np.stack(planes, axis=-1)
        unit = unit_from_header(vis_header, default="ADU/s")
    info: dict[str, Any] = {
        "label": label,
        "asinh": float(Config.STRETCH_SCALE_E),
        "pixscale": float(Config.VIS_PIXEL_SCALE_ARCSEC),
        # Every band is cut on the VIS grid, so the VIS WCS holds for all.
        "wcs": celestial_wcs_keywords(vis_header),
        "unit": unit,
    }
    if unit != "e-":
        # A cutout without MAGZERO: native values, the robust bright end at white.
        info["display_scale"] = _robust_display_scale(cube)
    return cube, info


# ---------------------------------------------------------------------------
# evaluation — per-object LR/SR/HR FITS in the shared eval store
# ---------------------------------------------------------------------------

_EVAL_TIER_FILES = {
    "LR": "original_stack.fits",
    "SR": "SR.fits",
    "mean": "mean.fits",
    "HR": "HR.fits",
    "std": "std.fits",
}
#: Chip order of the evaluation tiers (``BHR`` follows ``HR``).
_EVAL_TIER_ORDER = ["LR", "SR", "mean", "HR", "BHR", "std"]
_EVAL_TIER_LABELS = {"std": "stdSR", "mean": "Mean of members"}


def _read_eval_manifest(root: str) -> list[dict[str, str]]:
    """Rows of the shared eval store's ``manifest.csv`` (empty when absent)."""
    path = os.path.join(root, "manifest.csv")
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _eval_objects() -> list[dict[str, Any]]:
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
        tiers = [k for k, fn in _EVAL_TIER_FILES.items()
                 if os.path.isfile(os.path.join(obj_dir, fn))]
        # BHR is persisted by new synthetic evaluations and can be derived from
        # HR for older raw-target results, so it follows every available HR.
        if "HR" in tiers:
            tiers.insert(tiers.index("HR") + 1, "BHR")
        if not tiers:
            continue
        grade = (r.get("grade") or "").strip()
        position = {}
        ra, dec = _finite_float(r.get("ra")), _finite_float(r.get("dec"))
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


def _eval_meta(params: dict[str, str]) -> dict[str, Any]:
    objs = _eval_objects()
    # All tiers seen across the run, ordered LR→SR→mean→HR→BHR→std, for the chip strip.
    seen = {t for o in objs for t in o["tiers"]}
    tiers = [{"key": k, "label": _EVAL_TIER_LABELS.get(k, k), "unit": "e-"}
             for k in _EVAL_TIER_ORDER if k in seen]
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


def _eval_cube(index: int, tier: str, params: dict[str, str]):
    objs = _eval_objects()
    if index < 0 or index >= len(objs):
        raise ViewerError(404, "index out of range")
    obj = objs[index]
    root = os.path.abspath(Config.EVAL_RESULTS_DIR)
    asinh = float(Config.STRETCH_SCALE_E)
    key = next((k for k in (*_EVAL_TIER_FILES, "BHR") if k.lower() == tier.lower()), None)
    if key is None or key not in obj["tiers"]:
        raise ViewerError(404, f"{tier} not available for this object")
    # BHR comes from the raw HR: a persisted BHR.fits records the evaluation
    # target, but cannot respond to the viewer slider.
    path = os.path.join(root, obj["subdir"], _EVAL_TIER_FILES["HR" if key == "BHR" else key])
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
    cube = _as_hwc(data, layout="chw")
    if key == "BHR":
        cube = blur_target_array(
            cube, _bhr_fwhm_arcsec(params),
            pixel_scale_arcsec=Config.DEFAULT_PIXEL_SCALE,
        )
    is_lr = tier.lower() in {"lr", "original", "original_stack"}
    tier_scale = (Config.VIS_PIXEL_SCALE_ARCSEC if is_lr
                  else Config.DEFAULT_PIXEL_SCALE)
    display_tier = ("BHR (blurred HR)" if key == "BHR"
                    else _EVAL_TIER_LABELS.get(key, tier))
    return cube, {
            "label": f"{obj['label']} · {display_tier}", "asinh": asinh,
            "pixscale": float(tier_scale),
            "unit": unit_from_header(header, default="e-"),
            **_eval_tier_wcs(os.path.join(root, obj["subdir"]), is_lr=is_lr,
                             synthetic="HR" in obj["tiers"])}


def _eval_tier_wcs(obj_dir: str, *, is_lr: bool, synthetic: bool) -> dict[str, Any]:
    """``{"wcs": …}`` for an eval tier: the LR cutout's WCS, or that WCS ×2
    for every SR-grid tier (SR / mean / std share the SR grid). Synthetic
    objects (they carry an HR truth) have no sky position."""
    if synthetic:
        return {}
    lr = _file_wcs(os.path.join(obj_dir, _EVAL_TIER_FILES["LR"]))
    wcs = lr if is_lr else scaled_wcs_keywords(lr, 2)
    return {"wcs": wcs} if wcs else {}


# ---------------------------------------------------------------------------
# archive-fields — shared independent-pointing four-band archive samples
# ---------------------------------------------------------------------------

def _archive_fields_meta(_params: dict[str, str]) -> dict[str, Any]:
    status = archive_fields.availability()
    # This collection is the real side of the Synthetic–Real comparison, so it
    # offers only tiles that were not steered away from bright stars.
    fields = (
        list(archive_fields.iter_comparison_fields()) if status["ready"] else []
    )
    tier = {"key": "lr", "label": "Archive LR", "unit": "e-"}
    objects = []
    for field in fields:
        label_field = archive_fields.position_field(field)
        objects.append({
            "id": str(field.sample_id),
            "label": (
                f"{label_field} · pointing {field.source_sample_id + 1} · "
                f"{field.position_name} · sample {field.sample_id + 1}"
            ),
            "tiers": ["lr"],
            "sample_id": field.sample_id,
            "source_sample_id": field.source_sample_id,
            "parent_id": field.parent_id,
            # Position-derived label; the manifest's own string is kept.
            "field": label_field,
            "stored_field": field.field,
            "ra": field.ra,
            "dec": field.dec,
            "position_name": field.position_name,
        })
    return {
        "count": len(fields),
        "tiers": [tier],
        "default_tier": "lr",
        "band_names": list(BAND_NAMES),
        "archive": status,
        "objects": objects,
    }


def _archive_fields_cube(index: int, tier: str, _params: dict[str, str]):
    if tier.lower() != "lr":
        raise ViewerError(400, "archive fields provide only the LR tier")
    status = archive_fields.availability()
    if not status["ready"]:
        raise ViewerError(404, "multipoint archive collection is unavailable")
    fields = list(archive_fields.iter_comparison_fields())
    if index < 0 or index >= len(fields):
        raise ViewerError(404, "archive sample index out of range")
    field = fields[index]
    try:
        cube = archive_fields.load_field(field)
    except archive_fields.ArchiveFieldError as exc:
        raise ViewerError(415, str(exc)) from exc
    return cube, {
        "label": (
            f"Archive LR · {archive_fields.position_field(field)} · pointing "
            f"{field.source_sample_id + 1} · {field.position_name} · "
            f"sample {field.sample_id + 1}"
        ),
        "asinh": float(Config.STRETCH_SCALE_E),
        "pixscale": float(Config.VIS_PIXEL_SCALE_ARCSEC),
        "bands": list(BAND_NAMES),
        "transfer_group": "euclid",
        # load_field converts every band to electrons on the VIS grid.
        "unit": "e-",
        "wcs": _file_wcs(field.path, 1),
    }


# ---------------------------------------------------------------------------
# real-field — legacy ad-hoc single-pointing inference workspace
# ---------------------------------------------------------------------------

def _real_field_manifest(params: dict[str, str]) -> dict[str, Any]:
    identifier = (params.get("field") or "").strip()
    if identifier:
        try:
            with cached_fields.manifest_path(identifier).open() as f:
                return json.load(f)
        except (OSError, ValueError):
            raise ViewerError(404, "real field not cached") from None
    manifest = cached_fields.latest_field()
    if manifest is None:
        raise ViewerError(404, "no real Euclid field cached")
    return manifest


def _real_field_geometry(manifest: Mapping[str, Any]) -> tuple[int, int]:
    """``(tile_size, grid_side)`` of a cached field (LR pixels, tiles/side)."""
    tile = int(manifest.get("tile_size", cached_fields.TILE_SIZE) or cached_fields.TILE_SIZE)
    side = int(manifest.get("grid_side", cached_fields.GRID_SIDE) or cached_fields.GRID_SIDE)
    return tile, side


def _real_field_tile_wcs(manifest: Mapping[str, Any], index: int) -> dict[str, Any] | None:
    """LR WCS of one tile: the field's ``original_stack.fits`` WCS shifted by
    the tile's pixel offset (tiles are ``tile_size`` squares, row-major)."""
    field = _file_wcs(cached_fields.field_dir(str(manifest["field_id"]))
                      / "original_stack.fits")
    tile, side = _real_field_geometry(manifest)
    row, col = divmod(int(index), side)
    return shifted_wcs_keywords(field, dx=col * tile, dy=row * tile)


#: Labels of the SR cubes a field can hold beside its LR, by file prefix. ``sr``
#: is the mean of the networks that ran; ``comb_*`` combined them.
_REAL_FIELD_SR_LABELS = {
    "sr": "SR (mean)",
    "comb_spatial_gate": "spatial gate (convolutional, convex)",
    "comb_raw_incremental_minmeanmax_rbf": "minibatched convex all-asinh RBF",
    "comb_raw_incremental_frozen_minmeanmax_rbf": "frozen-block convex all-asinh RBF",
}


def _real_field_cube_path(manifest: Mapping[str, Any], tier: str, index: int) -> Path:
    return (cached_fields.field_dir(str(manifest["field_id"])) / "cubes"
            / f"{tier}_{index:03d}.npy")


def _real_field_meta(params: dict[str, str]) -> dict[str, Any]:
    manifest = _real_field_manifest(params)
    labels = list(manifest.get("member_labels", []) or [])
    saved = {"lr": "LR", **_REAL_FIELD_SR_LABELS, **{f"member{i}": f"SR {lb}" for i, lb in enumerate(labels)}}
    tiers = [{"key": key, "label": label, "unit": "e-",
              **({"hidden": True} if key.startswith("member") else {})}
             for key, label in saved.items()
             if _real_field_cube_path(manifest, key, 0).is_file()]
    keys = [t["key"] for t in tiers]
    count = int(manifest.get("count", 0) or 0)
    tile, side = _real_field_geometry(manifest)
    identifier = str(manifest.get("field_id", ""))
    objects = []
    for i in range(count):
        centre = _world_centre(_real_field_tile_wcs(manifest, i), tile, tile)
        objects.append({
            "id": f"{identifier}/{i:03d}",
            "label": f"tile {i + 1:03d} · row {i // side + 1}, col {i % side + 1}",
            "tiers": keys,
            **({"ra": centre[0], "dec": centre[1]} if centre else {}),
        })
    return {
        "count": count, "tiers": tiers, "default_tier": "sr" if "sr" in keys else "lr",
        "band_names": list(BAND_NAMES), "member_labels": labels, "objects": objects,
    }


def _real_field_cube(index: int, tier: str, params: dict[str, str]):
    manifest = _real_field_manifest(params)
    count = int(manifest.get("count", 0) or 0)
    if index < 0 or index >= count:
        raise ViewerError(404, "tile index out of range")
    path = _real_field_cube_path(manifest, tier, index)
    if not path.is_file():
        raise ViewerError(404, f"{tier} cube is not cached")
    cube = _as_hwc(np.load(path), layout="hwc")
    labels = list(manifest.get("member_labels", []) or [])
    if tier.startswith("member") and tier[6:].isdigit():
        mi = int(tier[6:])
        label = f"SR {labels[mi]}" if mi < len(labels) else tier
    else:
        label = "LR" if tier == "lr" else _REAL_FIELD_SR_LABELS.get(tier, tier)
    is_lr = tier.lower() == "lr"
    tier_scale = (Config.VIS_PIXEL_SCALE_ARCSEC if is_lr
                  else Config.DEFAULT_PIXEL_SCALE)
    lr_wcs = _real_field_tile_wcs(manifest, index)
    return cube, {"label": f"{label} · tile {index + 1:03d}",
                  "asinh": float(Config.STRETCH_SCALE_E),
                  "pixscale": float(tier_scale),
                  "unit": "e-",
                  "wcs": lr_wcs if is_lr else scaled_wcs_keywords(lr_wcs, 2)}


# ---------------------------------------------------------------------------
# psfs — one navigable object per spatial ePSF cluster, one tier per band
# ---------------------------------------------------------------------------

def _psf_paths() -> dict[str, str]:
    """Return the already-synchronised FASRC ePSF paths by band."""
    psf_dir = _cached_fasrc_psf_dir()
    if not psf_dir:
        return {}
    return {
        band.name: os.path.join(psf_dir, band.psf_fits_filename)
        for band in Config.BANDS
        if os.path.isfile(os.path.join(psf_dir, band.psf_fits_filename))
    }


def _psf_count(path: str) -> int:
    """Read the cluster count from FITS headers without materialising pixels."""
    with fits.open(path, memmap=True) as hdul:
        primary = cast(fits.PrimaryHDU, hdul[0])
        header_count = primary.header.get("NPSF")
        if header_count is not None:
            return max(1, int(cast(str | int, header_count)))
        image_hdus = [h for h in hdul if getattr(h, "data", None) is not None]
        return max(1, len(image_hdus) - 1) if len(image_hdus) > 1 else 1


def _psf_cluster_positions() -> list[dict[str, Any]]:
    """Cluster centroids from the synced metadata sidecar (``[]`` if absent)."""
    path = _cached_psf_clusters_json()
    if not path:
        return []
    try:
        with open(path) as handle:
            clusters = json.load(handle).get("clusters", [])
    except (OSError, ValueError, AttributeError):
        return []
    return [cluster if isinstance(cluster, dict) else {} for cluster in clusters]


def _psf_meta(_params: dict[str, str]) -> dict[str, Any]:
    paths = _psf_paths()
    counts = {name: _psf_count(path) for name, path in paths.items()}
    count = max(counts.values(), default=0)
    tiers = [
        {"key": name, "label": name, "disabled": name not in counts, "unit": "arb"}
        for name in BAND_NAMES
    ]
    positions = _psf_cluster_positions()
    objects = []
    for index in range(count):
        position = positions[index] if index < len(positions) else {}
        ra, dec = _finite_float(position.get("ra")), _finite_float(position.get("dec"))
        objects.append({
            "id": f"cluster-{index + 1:03d}",
            "label": f"PSF cluster {index + 1:03d}",
            "tiers": [name for name, n in counts.items() if index < n],
            **({"ra": ra, "dec": dec} if ra is not None and dec is not None else {}),
        })
    return {
        "count": count,
        "tiers": tiers,
        "default_tier": next(iter(counts), BAND_NAMES[0]),
        "band_names": list(BAND_NAMES),
        "objects": objects,
        "source": "FASRC cache",
        "render_mode": "log",
        "empty_label": "No synchronised FASRC PSFs are available.",
    }


def _psf_preview_warp_settings() -> tuple[float, float]:
    """Current persisted training warp ``(alpha_max, sigma)`` for the demo."""
    cfg = job_config.load()
    return float(cfg.psf_warp_alpha_max), float(cfg.psf_warp_sigma)


def _psf_cube(index: int, tier: str, params: dict[str, str]):
    if tier not in BAND_NAMES:
        raise ViewerError(400, f"bad PSF band: {tier}")
    path = _psf_paths().get(tier)
    if path is None:
        raise ViewerError(404, f"{tier} PSF not synchronised")

    with fits.open(path, memmap=True) as hdul:
        image_hdus = [
            image_hdu for raw_hdu in hdul
            if (image_hdu := _image_hdu(raw_hdu)) is not None
            and image_hdu.data is not None
        ]
        cluster_hdus = image_hdus[1:] if len(image_hdus) > 1 else image_hdus
        if index < 0 or index >= len(cluster_hdus):
            raise ViewerError(404, "PSF cluster out of range")
        hdu = cluster_hdus[index]
        data = np.asarray(hdu.data, dtype=np.float32).copy()
        header = hdu.header
        pixel_scale = float(cast(
            str | float,
            header.get("PXSCALE", header.get("PIXSCALE", 0.0)),
        ))
        n_stars = header.get("NSTARS")
        label = f"{tier} PSF · cluster {index + 1:03d}"
        if n_stars is not None:
            label += f" · {int(cast(str | int, n_stars)):,} stars"

    if params.get("psf_warp") == "1":
        try:
            preview_seed = int(params.get("psf_warp_seed", "0"))
        except ValueError as exc:
            raise ViewerError(400, "psf_warp_seed must be an integer") from exc
        if preview_seed < 0 or preview_seed > np.iinfo(np.uint32).max:
            raise ViewerError(400, "psf_warp_seed must be a uint32")

        # Derive both draws from the visible sample seed.  The same request
        # parameters therefore reproduce the same alpha + displacement field
        # in every band, exactly like one shared training PSFSample.
        alpha_max, sigma = _psf_preview_warp_settings()
        if alpha_max < 0.0 or sigma <= 0.0:
            raise ViewerError(400, "invalid persisted PSF warp settings")
        rng = np.random.default_rng(preview_seed)
        alpha = float(rng.uniform(0.0, alpha_max))
        warp_seed = int(rng.integers(
            0, np.iinfo(np.uint32).max, dtype=np.uint32,
        ))
        data = PSF(
            data=data,
            pixel_scale=pixel_scale,
        ).elastic_warp(
            alpha,
            sigma,
            seed=warp_seed,
        ).data
        # This label travels in ``X-Cube-Label``.  Werkzeug's development
        # server serialises HTTP headers as Latin-1, so keep parameter names
        # ASCII even though the React control can safely render Greek symbols.
        label += f" · warped alpha={alpha:.1f}, sigma={sigma:g} px"
    return _as_hwc(data), {
        "label": label,
        "asinh": float(Config.STRETCH_SCALE_E),
        "pixscale": pixel_scale,
        "unit": "arb",                    # normalised kernel, not on the sky
    }


# ---------------------------------------------------------------------------
# jwst-euclid — one saved paired field, preserving each native image grid
# ---------------------------------------------------------------------------

_PAIR_ID = re.compile(r"^[A-Za-z0-9._-]{1,220}$")


def _jwst_euclid_pair(params: dict[str, str]) -> tuple[dict[str, Any], str]:
    """Load a verified paired-field manifest without exposing its cache path."""
    identifier = (params.get("field") or "").strip()
    if not _PAIR_ID.fullmatch(identifier):
        raise ViewerError(404, "paired field not found")
    directory = jwst_euclid.pair_root() / identifier
    try:
        with (directory / "manifest.json").open(encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError):
        raise ViewerError(404, "paired field not found") from None
    if (not isinstance(manifest, dict)
            or not jwst_euclid._cached_pair_is_usable(directory, manifest)):
        raise ViewerError(404, "paired field is incomplete")
    return jwst_euclid.enrich_manifest_metadata(directory, manifest), str(directory)


def _pair_file(directory: str, relative: object) -> str:
    """Resolve a manifest FITS path below one saved-pair directory."""
    if not isinstance(relative, str) or not relative:
        raise ViewerError(404, "paired field product is missing")
    root = os.path.realpath(directory)
    path = os.path.realpath(os.path.join(root, relative))
    if os.path.commonpath((root, path)) != root or not os.path.isfile(path):
        raise ViewerError(404, "paired field product is missing")
    return path


def _pair_image(path: str) -> tuple[np.ndarray, Any, Any]:
    """Read the first usable celestial image from a cached pair FITS file."""
    try:
        with fits.open(path, memmap=False) as hdul:
            primary = cast(fits.PrimaryHDU, hdul[0]).header
            for raw_hdu in hdul:
                hdu = _image_hdu(raw_hdu)
                if hdu is None:
                    continue
                data = hdu.data
                if data is None or np.ndim(data) != 2:
                    continue
                header = hdu.header.copy()
                try:
                    wcs = WCS(header).celestial
                    if not wcs.has_celestial:
                        wcs = WCS(primary).celestial
                    if wcs.has_celestial:
                        return np.asarray(data, np.float32), header, wcs
                except Exception:  # noqa: BLE001 - heterogeneous archive headers
                    continue
    except OSError as exc:
        raise ViewerError(404, "paired field FITS is unreadable") from exc
    raise ViewerError(404, "paired field FITS has no celestial image")


def _pair_cube_and_header(path: str) -> tuple[np.ndarray, fits.Header]:
    """A 2-D image or a small channel-first cube from a pair product, plus
    the header of the HDU it came from (its WCS and ``BUNIT``)."""
    try:
        with fits.open(path, memmap=False) as hdul:
            for hdu in hdul:
                data = getattr(hdu, "data", None)
                if data is None or np.ndim(data) not in (2, 3):
                    continue
                return (_as_hwc(np.asarray(data, np.float32), layout="chw"),
                        hdu.header.copy())
    except OSError as exc:
        raise ViewerError(404, "paired field FITS is unreadable") from exc
    raise ViewerError(404, "paired field FITS has no image cube")


def _pair_cube(path: str) -> np.ndarray:
    """Read a 2-D image or a small channel-first cube from a pair product."""
    return _pair_cube_and_header(path)[0]


def _jwst_band_entries(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalise old one-product manifests and current multi-filter locations."""
    entries = manifest.get("jwst_bands", [])
    if isinstance(entries, list) and entries:
        return [dict(entry) for entry in entries if isinstance(entry, dict)]
    files = manifest.get("files", {}) or {}
    return [{
        "key": "jwst0",
        "filter": _jwst_band_name(manifest),
        "file": files.get("jwst_native"),
        "metadata": manifest.get("jwst_metadata", {}),
        "native_is_field_cutout": bool(manifest.get("jwst_native_is_field_cutout")),
    }]


def _pair_native_jwst(
    manifest: dict[str, Any], directory: str, entry: dict[str, Any],
) -> tuple[np.ndarray, Any]:
    """Return JWST at its source pixel scale, cropping legacy full products only."""
    data, _header, wcs = _pair_image(_pair_file(directory, entry.get("file")))
    if entry.get("native_is_field_cutout"):
        return data, wcs
    try:
        coordinate = SkyCoord(
            ra=float(manifest["ra_deg"]), dec=float(manifest["dec_deg"]), unit="deg", frame="icrs",
        )
        return jwst_euclid._native_sky_cutout(
            data, wcs, coordinate, float(manifest["size_arcsec"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ViewerError(404, "legacy JWST product has no usable field geometry") from exc


def _robust_display_scale(data: np.ndarray) -> float:
    """Return a display-only factor that puts the robust bright end at white.

    The canvas viewer uses ``30 * 100`` as its default white reference.  The
    archive products have unrelated units and calibrations, so this is not a
    flux conversion or a resampling operation; native FITS values stay intact.
    """
    finite = np.asarray(data, np.float32)
    finite = finite[np.isfinite(finite)]
    positive = finite[finite > 0]
    if positive.size:
        bright = float(np.nanpercentile(positive, 99.5))
    elif finite.size:
        bright = float(np.nanpercentile(np.abs(finite), 99.5))
    else:
        bright = 1.0
    return 3000.0 / max(bright, 1e-12)


def _jwst_sr_pixel_blur(
    cube: np.ndarray,
    info: Mapping[str, Any],
    *,
    sr_pixel_scale_arcsec: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a Gaussian whose FWHM is one SR pixel to native-grid JWST.

    The comparison tier deliberately stays on the JWST grid.  Converting the
    angular SR-pixel width to a native-JWST sigma avoids silently resampling
    either image, while the copied display scale ensures the native and
    blurred JWST tiers differ only by this convolution.
    """
    jwst_pixel_scale = float(info.get("pixscale", 0.0))
    if not math.isfinite(jwst_pixel_scale) or jwst_pixel_scale <= 0:
        raise ViewerError(404, "JWST pixel scale is unavailable for SR-matched blur")
    if not math.isfinite(sr_pixel_scale_arcsec) or sr_pixel_scale_arcsec <= 0:
        raise ViewerError(500, "SR pixel scale is invalid")

    sigma_pixels = (
        sr_pixel_scale_arcsec
        / jwst_pixel_scale
        / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    )
    source = np.asarray(cube, dtype=np.float32)
    sigma = (sigma_pixels, sigma_pixels, 0.0)
    finite = np.isfinite(source)
    if np.all(finite):
        blurred = gaussian_filter(source, sigma=sigma, mode="reflect")
    else:
        # FITS/WCS cutouts can carry NaN rims.  Normalised convolution keeps
        # them from poisoning neighbouring valid pixels, then restores the
        # original invalid footprint rather than inventing sky coverage.
        values = gaussian_filter(np.where(finite, source, 0.0), sigma=sigma, mode="reflect")
        weights = gaussian_filter(finite.astype(np.float32), sigma=sigma, mode="reflect")
        blurred = np.full_like(source, np.nan)
        np.divide(values, weights, out=blurred, where=weights > 1e-6)
        blurred[~finite] = np.nan

    blurred_info = dict(info)
    blurred_info["label"] = (
        f"{info.get('label') or 'JWST'} · Gaussian blur · "
        f"FWHM {sr_pixel_scale_arcsec:.3f}\" (1 SR px)"
    )
    return np.asarray(blurred, dtype=np.float32), blurred_info


def _jwst_band_name(manifest: dict[str, Any]) -> str:
    """Return the real JWST filter/pupil name, excluding non-band CLEAR."""
    metadata = manifest.get("jwst_metadata", {}) or {}
    candidates = (
        metadata.get("filter"),
        metadata.get("pupil"),
        manifest.get("jwst_filters"),
    )
    for candidate in candidates:
        text = str(candidate or "").strip().upper()
        if text and text not in {"CLEAR", "N/A", "NONE", "UNKNOWN"}:
            return text
    return "JWST"


def _saved_jwst_euclid_pairs() -> list[tuple[dict[str, Any], str]]:
    """Return saved paired fields in the stable location-carousel order."""
    pairs: list[tuple[dict[str, Any], str]] = []
    for manifest in jwst_euclid.saved_pairs():
        identifier = str(manifest.get("field_id") or "")
        if not _PAIR_ID.fullmatch(identifier):
            continue
        directory = jwst_euclid.pair_root() / identifier
        pairs.append((manifest, str(directory)))
    if not pairs:
        raise ViewerError(404, "no saved JWST × Euclid fields")
    return pairs


def _jwst_filter_wavelength_um(entry: Mapping[str, Any]) -> float:
    """Approximate a JWST filter pivot from its standard ``F###`` name."""
    text = str(entry.get("filter") or "").upper()
    match = re.search(r"F(\d{3,4})", text)
    return float(match.group(1)) / 100.0 if match else math.inf


def _jwst_approx_color_band(entry: Mapping[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Describe a JWST filter for display-only temperature colouring.

    Archive products can be expressed in different calibrated surface-brightness
    units and need their actual throughput curves for photometric colour work.
    The viewer therefore uses only the wavelength encoded in ``F###`` as an
    effective pivot and marks this path display-only.
    """
    name = str(entry.get("filter") or "").strip().upper()
    pivot_um = _jwst_filter_wavelength_um(entry)
    if not name or not math.isfinite(pivot_um):
        return None
    return name, {
        "pivot_um": pivot_um,
        # The JS temperature renderer only needs a relative normalisation.
        # Avoid exposing a fictitious JWST AB zero point or magnitude readout.
        "zeropoint_ab_e_total": 1.0,
        "display_only": True,
    }


def _jwst_colour_channel_groups(entries: list[dict[str, Any]]) -> tuple[list[int], list[int], list[int]]:
    """Assign every available filter to blue, green, or red display light."""
    ordered = sorted(range(len(entries)), key=lambda index: _jwst_filter_wavelength_um(entries[index]))
    if len(ordered) == 1:
        return ordered, ordered, ordered
    if len(ordered) == 2:
        return [ordered[0]], [ordered[0]], [ordered[1]]
    blue, green, red = (list(chunk) for chunk in np.array_split(np.asarray(ordered), 3))
    return blue, green, red


def _jwst_aligned_planes(
    manifest: dict[str, Any], directory: str,
) -> tuple[list[dict[str, Any]], list[np.ndarray], str, float, Any]:
    """Return the usable JWST planes on the finest native JWST display WCS
    (entries, planes, reference filter, reference pixel scale, reference WCS)."""
    loaded: list[tuple[dict[str, Any], np.ndarray, Any, float]] = []
    for entry in _jwst_band_entries(manifest):
        try:
            data, wcs = _pair_native_jwst(manifest, directory, entry)
        except ViewerError:
            continue
        metadata = entry.get("metadata", {}) or {}
        scales = metadata.get("pixel_scale_arcsec", [])
        scale = float(scales[0]) if isinstance(scales, list) and scales else math.inf
        if not math.isfinite(scale) or scale <= 0:
            scale = math.inf
        loaded.append((entry, np.asarray(data, np.float32), wcs, scale))
    if not loaded:
        raise ViewerError(404, "saved field has no usable JWST images")

    reference_index = min(range(len(loaded)), key=lambda index: loaded[index][3])
    reference_entry, reference_data, reference_wcs, reference_scale = loaded[reference_index]
    aligned_entries: list[dict[str, Any]] = []
    aligned_planes: list[np.ndarray] = []
    for entry, data, wcs, _scale in loaded:
        try:
            plane = data if wcs is reference_wcs else jwst_euclid.align_to_target(
                data, wcs, reference_wcs, reference_data.shape,
            )
        except Exception:  # noqa: BLE001 - a non-overlapping camera need not break colour
            continue
        if np.any(np.isfinite(plane)):
            aligned_entries.append(entry)
            aligned_planes.append(np.asarray(plane, np.float32))
    if not aligned_planes:
        raise ViewerError(404, "JWST cameras do not overlap on this field")
    reference_filter = str(reference_entry.get("filter") or "JWST")
    return (aligned_entries, aligned_planes, reference_filter, reference_scale,
            reference_wcs)


def _jwst_colour_cube(manifest: dict[str, Any], directory: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a display-only RGB composite while retaining the source FITS grids.

    Native JWST files remain untouched in the cache.  For the viewer only,
    every usable filter is sampled onto the finest saved JWST WCS, then split
    by wavelength into blue/green/red groups.  The aligned native brightnesses
    are combined directly: one shared display stretch is applied to the final
    cube, so inter-filter brightness ratios remain intact.
    """
    (aligned_entries, aligned_planes, reference_filter, reference_scale,
     reference_wcs) = _jwst_aligned_planes(manifest, directory)

    blue_indices, green_indices, red_indices = _jwst_colour_channel_groups(aligned_entries)

    def channel(indices: list[int]) -> np.ndarray:
        stack = np.stack([aligned_planes[index] for index in indices], axis=0)
        # WCS resampling leaves a NaN rim where a coarser camera has no source
        # pixels.  A fully empty edge is expected and transparent in display.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            plane = np.nanmedian(stack, axis=0)
        return np.nan_to_num(plane, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    blue, green, red = channel(blue_indices), channel(green_indices), channel(red_indices)
    cube = np.stack([red, green, blue], axis=-1)

    def names(indices: list[int]) -> str:
        return "+".join(str(aligned_entries[index].get("filter") or "JWST") for index in indices)

    return cube, {
        "label": (
            f"JWST colour | R {names(red_indices)} | G {names(green_indices)} | "
            f"B {names(blue_indices)} | display WCS {reference_filter}"
        ),
        "asinh": 0.05,
        "pixscale": reference_scale if math.isfinite(reference_scale) else 0.0,
        "bands": ["JWST-R", "JWST-G", "JWST-B"],
        "direct_rgb": True,
        "display_scale": _robust_display_scale(cube),
        "transfer_group": "jwst",
        "unit": "arb",                     # display-only colour composite
        "wcs": celestial_wcs_keywords(reference_wcs),
    }


def _jwst_temperature_cube(manifest: dict[str, Any], directory: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Build an approximate JWST temperature cube from native brightnesses."""
    (entries, planes, reference_filter, reference_scale,
     reference_wcs) = _jwst_aligned_planes(manifest, directory)
    bands_and_meta = [_jwst_approx_color_band(entry) for entry in entries]
    usable = [item for item in bands_and_meta if item is not None]
    if len(usable) < 2:
        raise ViewerError(404, "JWST temperature colour needs at least two named filters")
    names = [item[0] for item in usable]
    selected_planes = [
        np.nan_to_num(planes[index], nan=0.0, posinf=0.0, neginf=0.0)
        for index, item in enumerate(bands_and_meta) if item is not None
    ]
    cube = np.stack(selected_planes, axis=-1).astype(np.float32)
    return cube, {
        "label": (
            f"JWST temperature · approximate F### pivots ({'+'.join(names)}) | "
            f"display WCS {reference_filter}"
        ),
        "asinh": 100.0,
        "pixscale": reference_scale if math.isfinite(reference_scale) else 0.0,
        "bands": names,
        "display_scale": _robust_display_scale(cube),
        "transfer_group": "jwst",
        "unit": "arb",
        "wcs": celestial_wcs_keywords(reference_wcs),
    }


def _manifest_position(manifest: Mapping[str, Any]) -> dict[str, float]:
    """``{"ra", "dec"}`` of a pair/tile manifest (``ra_deg``/``dec_deg``)."""
    ra, dec = _finite_float(manifest.get("ra_deg")), _finite_float(manifest.get("dec_deg"))
    return {"ra": ra, "dec": dec} if ra is not None and dec is not None else {}


def _image_unit(path: str, default: str = "arb") -> str:
    """Viewer unit of the first HDU carrying a ``BUNIT`` (headers only);
    ``default`` (itself normalised, e.g. a manifest's ``"MJy/sr"``) else."""
    fallback = _UNIT_ALIASES.get("".join(default.lower().split()), default)
    try:
        with fits.open(path, memmap=True, lazy_load_hdus=True) as hdul:
            for hdu in hdul:
                if hdu.header.get("BUNIT"):
                    return unit_from_header(hdu.header, default=fallback)
    except OSError:
        pass
    return fallback


def _pair_lr_wcs(directory: str, relative: object) -> dict[str, Any] | None:
    """WCS of a pair/tile LR product (the HDU :func:`_pair_cube` reads)."""
    try:
        return celestial_wcs_keywords(_pair_cube_and_header(_pair_file(directory, relative))[1])
    except ViewerError:
        return None


def _jwst_euclid_meta(params: dict[str, str]) -> dict[str, Any]:
    pairs = _saved_jwst_euclid_pairs()
    seen_filters: set[str] = set()
    jwst_band_options = [{"value": "colour", "label": "JWST colour"}]
    filter_entries = sorted(
        (entry for manifest, _directory in pairs for entry in _jwst_band_entries(manifest)),
        key=_jwst_filter_wavelength_um,
    )
    for entry in filter_entries:
        band = str(entry.get("filter") or "").strip().upper()
        if not band or band in seen_filters:
            continue
        seen_filters.add(band)
        jwst_band_options.append({"value": band, "label": band})
    if len(seen_filters) >= 2:
        jwst_band_options.insert(1, {
            "value": "temperature",
            "label": "JWST temperature · approximate",
        })
    jwst_color_bands = dict(
        item for entry in filter_entries if (item := _jwst_approx_color_band(entry)) is not None
    )
    tiers = [
        {"key": "lr", "label": "LR · Euclid VIS"},
        {"key": "sr", "label": "SR · starfull combiner", "unit": "e-"},
        {"key": "jwst", "label": "JWST"},
        {"key": "jwst_blur", "label": "JWST · Gaussian blur · FWHM 1 SR px"},
    ]
    return {
        "count": len(pairs),
        "tiers": tiers,
        "default_tier": "lr",
        "band_names": list(BAND_NAMES),
        "color_label": "Euclid colour",
        "jwst_band_options": jwst_band_options,
        "extra_color_bands": jwst_color_bands,
        "missing_tier_labels": {"sr": "Generate SR"},
        "transfer_groups": ["euclid", "jwst"],
        "objects": [
            {
                "id": str(manifest.get("field_id") or index),
                **_manifest_position(manifest),
                "label": f"{index} · {manifest.get('target_name') or 'paired field'}",
                # Keep SR in every comparison row.  Before inference its tile
                # is an explicit "Generate SR" affordance rather than a hidden
                # tier, while after inference the same tile receives the result.
                "tiers": [tier["key"] for tier in tiers],
                "jwst_bands": ["colour"] + (
                    ["temperature"] if len(_jwst_band_entries(manifest)) >= 2 else []
                ) + [
                    str(entry.get("filter") or "").strip().upper()
                    for entry in _jwst_band_entries(manifest)
                    if str(entry.get("filter") or "").strip()
                ],
            }
            for index, (manifest, _directory) in enumerate(pairs)
        ],
    }


def _jwst_euclid_cube(index: int, tier: str, params: dict[str, str]):
    pairs = _saved_jwst_euclid_pairs()
    if not 0 <= index < len(pairs):
        raise ViewerError(404, "paired field index out of range")
    manifest, directory = pairs[index]
    files = manifest.get("files", {}) or {}
    inference = manifest.get("inference", {}) or {}
    inference_files = inference.get("files", {}) if isinstance(inference, dict) else {}
    lr_source = inference_files.get("lr") or files.get("euclid")
    if tier == "lr":
        cube, header = _pair_cube_and_header(_pair_file(directory, lr_source))
        bands = list(BAND_NAMES[:cube.shape[-1]])
        return cube, {
            "label": "LR · Euclid VIS",
            "asinh": float(Config.STRETCH_SCALE_E),
            "pixscale": float(Config.VIS_PIXEL_SCALE_ARCSEC),
            "bands": bands,
            "display_scale": _robust_display_scale(cube),
            "transfer_group": "euclid",
            "unit": unit_from_header(
                header, default="e-" if inference_files.get("lr") else "arb"),
            "wcs": celestial_wcs_keywords(header),
        }
    if tier == "sr":
        source = inference_files.get("starfull")
        if not source:
            raise ViewerError(404, "The starfull inference is not available for this field")
        cube = _pair_cube(_pair_file(directory, source))
        bands = list(BAND_NAMES[:cube.shape[-1]])
        return cube, {
            "label": _plain_label(str(inference.get("combiner_label") or "SR · starfull combiner")),
            "asinh": float(Config.STRETCH_SCALE_E),
            "pixscale": float(inference.get("pixel_scale_arcsec") or Config.DEFAULT_PIXEL_SCALE),
            "bands": bands,
            "display_scale": _robust_display_scale(cube),
            "transfer_group": "euclid",
            "unit": "e-",
            # SR grid = the LR grid magnified ×2 (one consistent rule).
            "wcs": scaled_wcs_keywords(
                _pair_lr_wcs(directory, lr_source), 2),
        }
    if tier in {"jwst", "jwst_blur"}:
        choice = str(params.get("jwst_band") or "colour").strip().upper()
        if choice in {"", "COLOUR"}:
            result = _jwst_colour_cube(manifest, directory)
        elif choice == "TEMPERATURE":
            result = _jwst_temperature_cube(manifest, directory)
        else:
            entry = next(
                (candidate for candidate in _jwst_band_entries(manifest)
                 if str(candidate.get("filter") or "").strip().upper() == choice),
                None,
            )
            if entry is None:
                raise ViewerError(404, f"JWST band {choice} is unavailable for this field")
            data, native_wcs = _pair_native_jwst(manifest, directory, entry)
            metadata = entry.get("metadata", {}) or {}
            scales = metadata.get("pixel_scale_arcsec", [])
            scale = float(scales[0]) if isinstance(scales, list) and scales else 0.0
            result = _as_hwc(data), {
                "label": f"JWST native · {choice} · display-normalised only",
                "asinh": 100.0,
                "pixscale": scale if math.isfinite(scale) else 0.0,
                "bands": [choice],
                "display_scale": _robust_display_scale(data),
                "transfer_group": "jwst",
                "unit": _image_unit(_pair_file(directory, entry.get("file")),
                                    default=str(metadata.get("units") or "arb")),
                "wcs": celestial_wcs_keywords(native_wcs),
            }
        if tier == "jwst_blur":
            sr_scale = float(inference.get("pixel_scale_arcsec") or Config.DEFAULT_PIXEL_SCALE)
            return _jwst_sr_pixel_blur(*result, sr_pixel_scale_arcsec=sr_scale)
        return result
    raise ViewerError(400, "bad paired-field tier")


# ---------------------------------------------------------------------------
# nexus-field — one full NEXUS mosaic covered by 255×255 Euclid tiles
# ---------------------------------------------------------------------------

def _nexus_field(params: dict[str, str]) -> tuple[dict[str, Any], str]:
    identifier = (params.get("field") or "").strip()
    if not _PAIR_ID.fullmatch(identifier):
        raise ViewerError(404, "NEXUS tiled field not found")
    manifest = jwst_euclid._read_nexus_field_manifest(identifier)
    if manifest is None:
        raise ViewerError(404, "NEXUS tiled field not found")
    return manifest, str(jwst_euclid.nexus_field_root() / identifier)


def _nexus_jwst_unit(tiles: list[Any]) -> str:
    """NEXUS NIRCam mosaics are MJy/sr; trust a tile's recorded unit first."""
    for tile in tiles:
        metadata = tile.get("jwst_metadata", {}) if isinstance(tile, Mapping) else {}
        recorded = str((metadata or {}).get("units") or "").strip()
        if recorded:
            return _UNIT_ALIASES.get("".join(recorded.lower().split()), recorded)
    return "MJy/sr"


def _nexus_field_meta(params: dict[str, str]) -> dict[str, Any]:
    manifest, directory = _nexus_field(params)
    tiles = manifest.get("tiles", [])
    if not isinstance(tiles, list) or not tiles:
        raise ViewerError(404, "NEXUS tiled field has no covered Euclid tiles")

    def _available_tiers(tile: Mapping[str, Any]) -> list[str]:
        lr_file = tile.get("lr_file")
        inference = tile.get("inference", {})
        files = inference.get("files", {}) if isinstance(inference, Mapping) else {}
        sr_file = files.get("starfull") if isinstance(files, Mapping) else None
        has_registered_lr = (
            isinstance(lr_file, str) and os.path.isfile(os.path.join(directory, lr_file))
        )
        has_sr = (
            isinstance(sr_file, str) and os.path.isfile(os.path.join(directory, sr_file))
        )
        tiers = ["lr"]
        if has_registered_lr or has_sr:
            tiers.append("sr")
        tiers.extend(("jwst", "jwst_blur"))
        return tiers

    jwst_unit = _nexus_jwst_unit(tiles)
    identifier = str(manifest.get("field_id") or "nexus")
    return {
        "count": len(tiles),
        "tiers": [
            {"key": "lr", "label": "LR · Euclid · 255 px", "unit": "e-"},
            {"key": "sr", "label": "SR · starfull combiner", "unit": "e-"},
            {"key": "jwst", "label": f"NEXUS {manifest.get('filter') or 'JWST'} (native)",
             "unit": jwst_unit},
            {"key": "jwst_blur", "label": "JWST · Gaussian blur · FWHM 1 SR px",
             "unit": jwst_unit},
        ],
        "default_tier": "lr",
        "band_names": list(BAND_NAMES),
        "color_label": "Euclid colour",
        "missing_tier_labels": {"sr": "Generate SR"},
        "transfer_groups": ["euclid", "jwst"],
        "objects": [{
            "id": f"{identifier}/{int(tile.get('index', index)):04d}",
            **_manifest_position(tile),
            "label": (
                f"{index} · RA {float(tile.get('ra_deg', 0.0)):.5f}, "
                f"Dec {float(tile.get('dec_deg', 0.0)):.5f}"
            ),
            "tiers": _available_tiers(tile),
            "jwst_bands": [str(manifest.get("filter") or "JWST")],
        } for index, tile in enumerate(tiles) if isinstance(tile, Mapping)],
    }


def _nexus_field_cube(index: int, tier: str, params: dict[str, str]):
    manifest, directory = _nexus_field(params)
    tiles = manifest.get("tiles", [])
    if not isinstance(tiles, list) or not 0 <= index < len(tiles):
        raise ViewerError(404, "NEXUS tiled field index out of range")
    tile = tiles[index]
    if not isinstance(tile, Mapping):
        raise ViewerError(404, "NEXUS tile is invalid")
    lr_source = tile.get("lr_file") or tile.get("euclid_file")
    if tier == "lr":
        cube, header = _pair_cube_and_header(_pair_file(directory, lr_source))
        bands = list(BAND_NAMES[:cube.shape[-1]])
        return cube, {
            "label": "LR · Euclid VIS+Y+J+H · matched 255 × 255 tile" if len(bands) == 4
            else "Euclid VIS · matched 255 × 255 tile",
            "asinh": float(Config.STRETCH_SCALE_E),
            "pixscale": float(Config.VIS_PIXEL_SCALE_ARCSEC),
            # The registered NEXUS Euclid cube is already in the same raw
            # electron units as the real-tile LR in Sky › Targets.  Do not
            # apply the archive-only robust scale here: it made faint
            # background/noise much brighter before the shared asinh clip.
            "bands": bands,
            "transfer_group": "euclid",
            "unit": "e-",
            "wcs": celestial_wcs_keywords(header),
        }
    if tier == "sr":
        inference = tile.get("inference", {}) if isinstance(tile, Mapping) else {}
        files = inference.get("files", {}) if isinstance(inference, Mapping) else {}
        source = files.get("starfull") if isinstance(files, Mapping) else None
        if not isinstance(source, str) or not source:
            raise ViewerError(404, "The starfull inference is not available for this NEXUS tile")
        cube = _pair_cube(_pair_file(directory, source))
        return cube, {
            "label": _plain_label(str(inference.get("combiner_label") or "SR · starfull combiner")),
            "asinh": float(Config.STRETCH_SCALE_E),
            "pixscale": float(inference.get("pixel_scale_arcsec") or Config.DEFAULT_PIXEL_SCALE),
            "bands": list(BAND_NAMES[:cube.shape[-1]]),
            "transfer_group": "euclid",
            "unit": "e-",
            # SR grid = the tile's LR grid magnified ×2 (one consistent rule).
            "wcs": scaled_wcs_keywords(_pair_lr_wcs(directory, lr_source), 2),
        }
    if tier in {"jwst", "jwst_blur"}:
        cube, header = _pair_cube_and_header(_pair_file(directory, tile.get("jwst_file")))
        metadata = tile.get("jwst_metadata", {}) if isinstance(tile, Mapping) else {}
        scales = metadata.get("pixel_scale_arcsec", []) if isinstance(metadata, Mapping) else []
        scale = float(scales[0]) if isinstance(scales, list) and scales else 0.0
        result = cube, {
            "label": f"NEXUS native · {manifest.get('filter') or 'JWST'}",
            "asinh": 100.0, "pixscale": scale if math.isfinite(scale) else 0.0,
            "bands": [str(manifest.get("filter") or "JWST")],
            "display_scale": _robust_display_scale(cube),
            "transfer_group": "jwst",
            "unit": unit_from_header(header, default=_nexus_jwst_unit([tile])),
            "wcs": celestial_wcs_keywords(header),
        }
        if tier == "jwst_blur":
            inference = tile.get("inference", {}) if isinstance(tile, Mapping) else {}
            sr_scale = float(
                inference.get("pixel_scale_arcsec") or Config.DEFAULT_PIXEL_SCALE
            ) if isinstance(inference, Mapping) else float(Config.DEFAULT_PIXEL_SCALE)
            return _jwst_sr_pixel_blur(*result, sr_pixel_scale_arcsec=sr_scale)
        return result
    raise ViewerError(400, "bad NEXUS tiled-field tier")


# ---------------------------------------------------------------------------
# real — any real tile of the real-tile store (contract C9)
# ---------------------------------------------------------------------------
#
# ``?source=`` picks the real-tile source (nexus, tile, field, archive, eval,
# poster, pair); ``?models=`` (comma list of model specs) the ``m:<spec>``
# tiers — default: every spec with at least one output in the source. A tile's
# outputs are the C9 store merged with its legacy SRs (NEXUS whole-field /
# pair inference, poster), see ``tile_results.tile_outputs``. Object ids are the
# real-tile ids, so ``?id=`` works as for every collection.

_SPEC_ORDER = ("production",)
#: Default tier order after production: universal models, milestones.
_SPEC_PREFIX_ORDER = (model_specs.UNIVERSAL_PREFIX, model_specs.MILESTONE_PREFIX)


def _real_source(params: dict[str, str]) -> str:
    source = (params.get("source") or "").strip()
    try:
        return tile_entry.check_source(source)
    except tile_entry.RealTileError as exc:
        raise ViewerError(404, str(exc)) from exc


def _real_default_specs(outputs: list[dict[str, Any]]) -> list[str]:
    """The specs with an output on some tile that the panel lists: production
    and the models from :data:`model_specs.PANEL_FIRST_MODEL` on (older
    outputs stay on disk; ``?models=`` still names any spec)."""
    seen = {spec for tile in outputs for spec in tile if model_specs.is_panel_spec(spec)}

    def order(spec: str) -> tuple[int, list]:
        # natural order: milestone:member_257@200000 before …@1000000
        natural = [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", spec)]
        if spec in _SPEC_ORDER:
            return _SPEC_ORDER.index(spec), natural
        rank = next((i for i, prefix in enumerate(_SPEC_PREFIX_ORDER)
                     if spec.startswith(prefix)), len(_SPEC_PREFIX_ORDER))
        return len(_SPEC_ORDER) + rank, natural

    return sorted(seen, key=order)


def _real_specs(params: dict[str, str], outputs: list[dict[str, Any]]) -> list[str]:
    raw = params.get("models")
    if not raw:
        return _real_default_specs(outputs)
    try:
        return model_specs.parse_specs(raw)
    except ValueError as exc:
        raise ViewerError(400, str(exc)) from exc


def _plain_label(label: str) -> str:
    """A served label in the console's plain words: the regime names in lower
    case ("Mean of 30 STARFULL members" → "Mean of 30 starfull members")."""
    return re.sub(r"\bSTAR(?:FULL|LESS)\b", lambda m: m.group(0).lower(), str(label))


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


def _real_tier_label(spec: str, catalog_label: str | None,
                     records: list[tuple[Mapping[str, Any], str]]) -> str:
    """The tier label of a model spec over the tiles that have its output
    (``records`` = ``(sidecar, state)`` per tile). A legacy output that is not
    the current model (an older poster / NEXUS run) is NOT the catalogue's
    model: when every output is one, the label names what is served — the
    kind, the member count(s) and "legacy"; when only some are, it says how
    many. A member or universal model no longer in the catalogue keeps its
    catalogue name ("Universal 211")."""
    base = _plain_label(catalog_label or _spec_label(spec))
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


def _real_meta(params: dict[str, str]) -> dict[str, Any]:
    source = _real_source(params)
    entries = listing.list_entries(source)
    catalog = {item.spec: item for item in model_list.list_specs()}
    current = {spec: item.fingerprint for spec, item in catalog.items()}
    tile_outputs = [tile_results.tile_outputs(entry, current) for entry in entries]
    specs = _real_specs(params, tile_outputs)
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
        label = _real_tier_label(spec, item.label if item else None, records)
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


def _real_entry(index: int, params: dict[str, str]) -> tile_entry.TileEntry:
    entries = listing.list_entries(_real_source(params))
    if not 0 <= index < len(entries):
        raise ViewerError(404, "real tile index out of range")
    return entries[index]


def _pixscale_of(header: Any, default: float) -> float:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            matrix = WCS(header).celestial.pixel_scale_matrix
        return float(math.sqrt(abs(np.linalg.det(matrix))) * 3600.0)
    except Exception:  # noqa: BLE001 - heterogeneous headers
        return default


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
        "pixscale": _pixscale_of(reference["header"], 0.0), "bands": names,
        "display_scale": _robust_display_scale(cube), "transfer_group": "jwst",
        "unit": unit_from_header(reference["header"], default=reference["unit"]),
        "wcs": celestial_wcs_keywords(reference["header"]),
        "jwst_bands": names,
    }


def _nexus_color_bands() -> dict[str, dict[str, Any]]:
    """Colour-meta entries of the NIRCam filters matched to the Euclid bands:
    display-only (no invented AB zero point), each naming its ``euclid_band``."""
    out = {}
    for band, name in Config.JWST_PARTNER_FILTER.items():
        described = _jwst_approx_color_band({"filter": name})
        if described is not None:
            out[name] = {**described[1], "euclid_band": band}
    return out


def _real_cube(index: int, tier: str, params: dict[str, str]):
    entry = _real_entry(index, params)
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
            "pixscale": _pixscale_of(plane["header"], 0.0), "bands": [plane["band"]],
            "display_scale": _robust_display_scale(cube), "transfer_group": "jwst",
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
            "label": (_plain_label(f"{meta.get('label') or spec}")
                      + (" · legacy" if meta.get("legacy") else "")
                      + ("" if state == "current" else f" · {state}")),
            "asinh": float(Config.STRETCH_SCALE_E),
            "pixscale": float(entry.pixscale) / output_store.SR_FACTOR,
            "bands": list(BAND_NAMES[:cube.shape[-1]]), "transfer_group": "euclid",
            "unit": "e-", "wcs": celestial_wcs_keywords(header),
            "model_state": state, "legacy": bool(meta.get("legacy")),
        }
    raise ViewerError(400, f"bad real-tile tier {tier!r} (lr, jwst, m:<spec>)")


# ---------------------------------------------------------------------------
# fits — any image HDU of any inspectable FITS file (the Files workspace)
# ---------------------------------------------------------------------------
# params: ``path`` (project-relative, jailed to the inspectable roots), ``hdu``
# (an image HDU index, or ``b:<prefix>`` for a 4-band HDU group; default the
# first band group, else the first viewable image), ``stack`` (``bands`` default: a 3-D cube whose planes
# are the four Euclid bands is one colour cube; ``planes``: one object per
# plane), ``bin`` (display bin ≥ 1; default auto, sides ≤ 2048), ``render``
# (``log``). Objects are the selected HDU's planes; tiers are every viewable
# image HDU (``h<index>``) and band group (``b:<prefix>``), so HDUs compare
# side by side (pan/zoom/lens/residuals matched through their WCS).

_FITS_SUMMARY_CACHE: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()
_FITS_SUMMARY_CACHE_MAX = 64
#: Tiers beyond this many (other than the selected one) are hidden chips.
_FITS_SHOWN_TIERS = 12
_FITS_CHANNEL = re.compile(r"[^A-Za-z0-9_.+-]")


def _fits_file(params: dict[str, str]) -> tuple[str, dict[str, Any]]:
    raw = (params.get("path") or "").strip()
    if not raw:
        raise ViewerError(400, "pass ?path=<project-relative FITS path>")
    try:
        real = _resolve_inspectable_fits(raw)
    except HTTPException as exc:
        raise ViewerError(exc.code or 400, exc.description or "bad FITS path") from exc
    stat = os.stat(real)
    key = (real, int(stat.st_mtime_ns), int(stat.st_size))
    summary = _FITS_SUMMARY_CACHE.get(key)
    if summary is None:
        try:
            summary = fits_inspect.file_summary(real)
        except fits_inspect.InspectError as exc:
            raise ViewerError(exc.code, str(exc)) from exc
        _FITS_SUMMARY_CACHE[key] = summary
        if len(_FITS_SUMMARY_CACHE) > _FITS_SUMMARY_CACHE_MAX:
            _FITS_SUMMARY_CACHE.popitem(last=False)
    else:
        _FITS_SUMMARY_CACHE.move_to_end(key)
    return real, summary


def _fits_images(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [h for h in summary["hdus"] if h.get("type") == "image" and h.get("viewable")]


def _fits_stacked(hdu: Mapping[str, Any], params: dict[str, str]) -> bool:
    """A 3-D cube of the four Euclid bands, served as one colour cube."""
    return (hdu.get("ndim") == 3 and bool(hdu.get("bands"))
            and (params.get("stack") or "bands") != "planes")


def _fits_selected(params: dict[str, str], summary: Mapping[str, Any]) -> dict[str, Any]:
    """The HDU (or band group) whose planes are the objects."""
    images = _fits_images(summary)
    groups = summary.get("band_groups") or []
    raw = (params.get("hdu") or "").strip()
    if raw.startswith("b:"):
        for group in groups:
            if group["id"] == raw:
                return {"group": group, "key": group["id"]}
        raise ViewerError(404, f"no band group {raw!r} in this file")
    if raw:
        try:
            wanted = int(raw)
        except ValueError as exc:
            raise ViewerError(400, f"bad hdu {raw!r}") from exc
        for hdu in summary["hdus"]:
            if hdu["index"] == wanted:
                if hdu in images:
                    return {"hdu": hdu, "key": f"h{wanted}"}
                raise ViewerError(415, f"HDU {wanted} ({hdu.get('name')}) is not a viewable image: "
                                       f"{hdu.get('reason') or hdu.get('type')}")
        raise ViewerError(404, f"no HDU {wanted} in this file")
    # A file of band HDUs opens as its colour composite (as the Files page).
    if groups:
        return {"group": groups[0], "key": groups[0]["id"]}
    if images:
        return {"hdu": images[0], "key": f"h{images[0]['index']}"}
    raise ViewerError(415, "this file has no image HDU to display")


def _fits_unit(bunit: str | None) -> str:
    return unit_from_header({"BUNIT": bunit or ""}, default="arb")


def _fits_bin(params: dict[str, str]) -> int | None:
    raw = (params.get("bin") or "").strip()
    if not raw or raw == "auto":
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ViewerError(400, f"bad bin {raw!r}") from exc
    if value < 1 or value > 256:
        raise ViewerError(400, "bin must be 1–256")
    return value


def _fits_tier_serves(hdu: Mapping[str, Any], plane: int, params: dict[str, str]) -> bool:
    planes = int(hdu.get("planes") or 0)
    return _fits_stacked(hdu, params) or planes == 1 or plane < planes


_NISP_HDU_SUFFIX = re.compile(r"(^|_)([YJH])_E$", re.IGNORECASE)


def _fits_hdu_label(name: str | None, index: int) -> str:
    """An image HDU's tier label: its name in words first, the index second
    ("LR_VIS" → "LR VIS · HDU 1", "SR_Y_E" → "SR Y · HDU 6"), so the chip
    (the part before " · ") says what the image is."""
    raw = str(name or "").strip()
    pretty = _NISP_HDU_SUFFIX.sub(r"\1\2", raw).replace("_", " ").strip()
    return f"{pretty} · HDU {index}" if pretty else f"HDU {index}"


def _fits_group_label(group: Mapping[str, Any]) -> str:
    """A 4-band HDU group's label: "LR colour · VIS Y J H"."""
    head = str(group.get("prefix") or "").rstrip("_- ").strip()
    bands = " ".join(_NISP_HDU_SUFFIX.sub(r"\1\2", str(b)) for b in group.get("bands") or BAND_NAMES)
    return f"{head} colour · {bands}" if head else f"Colour · {bands}"


#: White-point cache: (file, mtime, size, selection) → the plane's bright end (e⁻).
_FITS_WHITE_CACHE: OrderedDict[tuple[Any, ...], float | None] = OrderedDict()
#: The percentile the white point of a bright file sits at: the core of the
#: poster galaxy (VIS 12.2 AB, 0.1 % of its pixels above 31 k e⁻) keeps its
#: structure; a few hot pixels above it do not set the scale.
_FITS_WHITE_PERCENTILE = 99.99


def _fits_white(real: str, selected: Mapping[str, Any]) -> float | None:
    """The bright end (e⁻) of the selected HDU's first plane (a group's VIS
    HDU), or None when the selection is not in electrons (or has no finite
    pixel). Archive-rate groups count in electrons (MAGZERO), as served."""
    group, hdu = selected.get("group"), selected.get("hdu")
    source = group if group is not None else hdu
    if source is None:
        return None
    stat = os.stat(real)
    key = (real, int(stat.st_mtime_ns), int(stat.st_size), selected["key"])
    if key in _FITS_WHITE_CACHE:
        _FITS_WHITE_CACHE.move_to_end(key)
        return _FITS_WHITE_CACHE[key]
    white: float | None = None
    bunit = source.get("bunit")
    index = int(group["hdus"][0]) if group is not None else int(hdu["index"])
    band = (group["bands"][0] if group is not None else hdu.get("band"))
    try:
        served = fits_inspect.read_plane(real, index, 0)
    except fits_inspect.InspectError:
        served = None
    if served is not None:
        factor = 1.0 if _fits_unit(bunit) == "e-" else _fits_electron_factor(served, bunit, band)
        finite = served.data[np.isfinite(served.data)]
        if factor is not None and finite.size:
            white = float(np.percentile(finite, _FITS_WHITE_PERCENTILE)) * float(factor)
    _FITS_WHITE_CACHE[key] = white
    if len(_FITS_WHITE_CACHE) > _FITS_SUMMARY_CACHE_MAX:
        _FITS_WHITE_CACHE.popitem(last=False)
    return white


def _fits_meta(params: dict[str, str]) -> dict[str, Any]:
    real, summary = _fits_file(params)
    _fits_bin(params)
    selected = _fits_selected(params, summary)
    images = _fits_images(summary)
    groups = summary.get("band_groups") or []
    tiers: list[dict[str, Any]] = []
    for position, hdu in enumerate(images):
        key = f"h{hdu['index']}"
        tier = {"key": key, "label": _fits_hdu_label(hdu.get("name"), int(hdu["index"])),
                "unit": _fits_unit(hdu.get("bunit"))}
        if position >= _FITS_SHOWN_TIERS and key != selected["key"]:
            tier["hidden"] = True
        tiers.append(tier)
    for group in groups:
        tiers.append({"key": group["id"], "label": _fits_group_label(group),
                      "unit": _fits_unit(group.get("bunit"))})

    wcs = (selected.get("group") or selected.get("hdu") or {}).get("wcs")
    position = ({"ra": float(wcs["ra"]), "dec": float(wcs["dec"])} if wcs else {})
    hdu = selected.get("hdu")
    if hdu is None or _fits_stacked(hdu, params):
        label = "4-band colour" if hdu is None else f"{hdu['name']} · bands"
        objects = [{"id": "p0", "label": label, **position}]
        planes = 1
    else:
        shape = tuple(hdu["shape"])
        planes = min(int(hdu["planes"]), fits_inspect.MAX_PLANES)
        keys = [t["key"] for t in tiers]
        by_key = {f"h{h['index']}": h for h in images}
        objects = []
        for plane in range(planes):
            serving = [k for k in keys if k.startswith("b:") or _fits_tier_serves(by_key[k], plane, params)]
            objects.append({
                "id": f"p{plane}",
                "label": fits_inspect.plane_label(shape, plane, hdu.get("bands")),
                "tiers": serving, **position,
            })
    meta: dict[str, Any] = {
        "count": len(objects),
        "tiers": tiers,
        "default_tier": selected["key"],
        "band_names": list(BAND_NAMES),
        "objects": objects,
        "source": _safe_relpath(real),
        "empty_label": "No image planes in this HDU.",
        "fits": {
            "path": _safe_relpath(real), "hdu": selected["key"], "planes": planes,
            "planes_truncated": bool(hdu is not None and int(hdu.get("planes") or 0) > planes),
            "stacked": bool(hdu is None or _fits_stacked(hdu, params)),
        },
    }
    if (params.get("render") or "") == "log":
        meta["render_mode"] = "log"
    else:
        # A bright file (the poster galaxy's core is ~100× the default white of
        # 30·K0 = 3000 e⁻): its white point moves to the plane's bright end, so
        # the core keeps its structure; every tier of the file shares it.
        white = _fits_white(real, selected)
        if white is not None and white > 30.0 * float(Config.STRETCH_SCALE_E):
            meta["default_asinh"] = white / 30.0
    return meta


def _fits_channel(name: str | None, fallback: str) -> str:
    cleaned = _FITS_CHANNEL.sub("_", str(name or ""))[:32].strip("_")
    return cleaned or fallback


def _fits_plane_info(served: fits_inspect.Plane) -> tuple[dict[str, Any] | None, float]:
    """The compact WCS and pixel scale (″) of a served (binned) plane."""
    wcs, _constructed = fits_inspect.celestial_wcs(served.header, served.full_shape, served.primary)
    keywords = celestial_wcs_keywords(fits_inspect.binned_wcs(wcs, served.bin, served.offset))
    if wcs is not None:
        matrix = np.asarray(wcs.pixel_scale_matrix, dtype=np.float64)
        scale = math.sqrt(abs(float(np.linalg.det(matrix)))) * 3600.0
    else:
        raw = served.header.get("PIXSCALE", served.header.get("PXSCALE", 0.0))
        try:
            scale = float(cast(str | float, raw) or 0.0)
        except (TypeError, ValueError):
            scale = 0.0
    if not (math.isfinite(scale) and scale > 0):
        # No WCS and no PIXSCALE: assume the Euclid VIS grid (the wire format
        # needs a positive scale); the Files page says the scale is assumed.
        scale = float(Config.VIS_PIXEL_SCALE_ARCSEC)
    return keywords, scale * served.bin


def _fits_electron_factor(served: fits_inspect.Plane, bunit: str | None, band: str | None) -> float | None:
    """e⁻ per ADU/s of an archive-rate Euclid band plane (its ``MAGZERO``), else None."""
    if _fits_unit(bunit) != "ADU/s" or band not in BAND_NAMES:
        return None
    raw = served.header.get("MAGZERO", (served.primary or {}).get("MAGZERO"))
    try:
        magzero = float(cast(str | float, raw))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(magzero):
        return None
    return adu_per_s_to_electrons_factor(magzero, Config.get_band(band))


def _fits_read(real: str, hdu: int, plane: int, bin_factor: int | None) -> fits_inspect.Plane:
    try:
        return fits_inspect.read_plane(real, hdu, plane, bin=bin_factor)
    except fits_inspect.InspectError as exc:
        raise ViewerError(exc.code, str(exc)) from exc


def _fits_cube(index: int, tier: str, params: dict[str, str]):
    real, summary = _fits_file(params)
    bin_factor = _fits_bin(params)
    selected = _fits_selected(params, summary)
    tier = tier or selected["key"]
    if index < 0:
        raise ViewerError(404, "index out of range")
    if tier.startswith("b:"):
        group = next((g for g in summary.get("band_groups") or [] if g["id"] == tier), None)
        if group is None:
            raise ViewerError(404, f"no band group {tier!r}")
        served = [_fits_read(real, h, 0, bin_factor) for h in group["hdus"]]
        head, bands = served[0], list(group["bands"])
        name, bunit = _fits_group_label(group), group.get("bunit")
        factors = [_fits_electron_factor(p, bunit, b) for p, b in zip(served, bands, strict=True)]
        if all(f is not None for f in factors):
            # Archive-rate bands: one colour cube in electrons (MAGZERO), so the
            # composite colours are physical, as in every other collection.
            cube = np.stack([p.data * np.float32(f) for p, f in zip(served, factors, strict=True)], axis=-1)
            bunit, name = "electron", f"{name} · e- via MAGZERO"
        else:
            cube = np.stack([p.data for p in served], axis=-1)
    elif tier.startswith("h"):
        try:
            hdu_index = int(tier[1:])
        except ValueError as exc:
            raise ViewerError(400, f"bad tier {tier!r}") from exc
        hdu = next((h for h in _fits_images(summary) if h["index"] == hdu_index), None)
        if hdu is None:
            raise ViewerError(404, f"HDU {hdu_index} is not a viewable image")
        bunit = hdu.get("bunit")
        if _fits_stacked(hdu, params):
            served = [_fits_read(real, hdu_index, k, bin_factor) for k in range(int(hdu["planes"]))]
            cube = np.stack([p.data for p in served], axis=-1)
            head, bands = served[0], list(hdu["bands"])
            name = f"{hdu['name']} · bands"
        else:
            plane = 0 if int(hdu["planes"]) == 1 else index
            if plane >= int(hdu["planes"]):
                raise ViewerError(404, f"HDU {hdu_index} has no plane {plane}")
            head = _fits_read(real, hdu_index, plane, bin_factor)
            cube = head.data[..., None]
            plane_name = fits_inspect.plane_label(head.shape, plane, hdu.get("bands"))
            bands_of = hdu.get("bands") if len(head.shape) == 3 else None
            band = hdu.get("band") or (bands_of[plane] if bands_of else None)
            bands = [_fits_channel(band or hdu["name"], "data")]
            name = hdu["name"] if plane_name == "image" else f"{hdu['name']} · {plane_name}"
    else:
        raise ViewerError(400, f"bad tier {tier!r}")
    keywords, pixscale = _fits_plane_info(head)
    unit = _fits_unit(bunit)
    label = name + (f" · binned x{head.bin}" if head.bin > 1 else "")
    info: dict[str, Any] = {
        "label": label.encode("latin-1", "replace").decode("latin-1"),
        "asinh": float(Config.STRETCH_SCALE_E),
        "pixscale": pixscale,
        "unit": unit,
        "wcs": keywords,
        "bands": tuple(bands),
    }
    factor = _fits_electron_factor(head, bunit, bands[0]) if len(bands) == 1 else None
    if factor is not None:
        # An archive-rate band: display as its electrons (MAGZERO), readout native.
        info["display_scale"] = factor
    elif unit != "e-":
        # Unknown units: put the robust bright end at white (display only; the
        # served values and the readout stay native).
        info["display_scale"] = _robust_display_scale(cube)
    return cube, info


# ---------------------------------------------------------------------------
# study — a model study's attached fields, from the fetched-field cache
# ---------------------------------------------------------------------------
#
# ``?study=<id>``. Objects are the study's attached fields (``id`` = the field
# id); a field's cubes are served only once "Fetch field" copied it from
# holylabs into the local cache — before that every cube is a 404 saying so
# (the viewer never triggers a fetch). ``sr`` is the study's combined SR,
# ``member<i>`` the SR of its i-th network (hidden).

_STUDY_TIERS = [
    {"key": "lr", "label": "LR", "unit": "e-"},
    {"key": "sr", "label": "SR · production gate", "unit": "e-"},
    {"key": "mean", "label": "Mean of members", "unit": "e-"},
    {"key": "hr", "label": "HR", "unit": "e-"},
    {"key": "bhr", "label": "BHR (blurred HR)", "unit": "e-"},
    {"key": "mask", "label": "Blackout holes", "unit": "arb"},
]
_STUDY_PRODUCTS = {"lr": "lr", "sr": "gate", "mean": "mean", "hr": "hr", "mask": "mask"}


def _study_manifest(params: dict[str, str]) -> dict[str, Any]:
    try:
        return StudyStore().manifest(str(params.get("study") or ""))
    except StudyError as exc:
        raise ViewerError(exc.code, str(exc)) from exc


def _study_field_tiers(record: Mapping[str, Any], fetched_members: list[int]) -> list[str]:
    """The object's tiers: every product tier it has, and only the member
    tiers already fetched (the others are dimmed with their reason from
    ``missing_tier_labels``)."""
    products = record.get("products") or {}
    keys = [key for key, product in _STUDY_PRODUCTS.items() if product in products]
    if "hr" in products:
        keys.insert(keys.index("hr") + 1, "bhr")
    return keys + [f"member{i}" for i in fetched_members]


def _study_meta(params: dict[str, str]) -> dict[str, Any]:
    manifest = _study_manifest(params)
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
            "tiers": _study_field_tiers(f, fetched_members)})
    tiers = [dict(t) for t in _STUDY_TIERS]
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


def _study_cube(index: int, tier: str, params: dict[str, str]):
    manifest = _study_manifest(params)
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
    elif tier in _STUDY_PRODUCTS or tier == "bhr":
        product = _STUDY_PRODUCTS.get(tier, "hr")
        label = next(t["label"] for t in _STUDY_TIERS if t["key"] == tier)
    else:
        raise ViewerError(400, "bad tier")
    try:
        cube = cache.load(study_id, fid, product)
        meta = cache.read_json(study_id, fid, "field.json")
    except (FileNotFoundError, OSError, ValueError) as exc:
        raise ViewerError(404, f"{fid} has no {tier} tier") from exc
    cache.touch(study_id, fid, product)
    cube = _as_hwc(np.asarray(cube, np.float32), layout="hwc")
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


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

_Meta = Callable[[dict[str, str]], dict[str, Any]]
_Cube = Callable[[int, str, dict[str, str]], tuple[np.ndarray, dict[str, Any]]]

_REGISTRY: dict[str, tuple[_Meta, _Cube]] = {
    "sky": (_sky_meta, _sky_cube),
    "cutouts": (_cutouts_meta, _cutouts_cube),
    "evaluation": (_eval_meta, _eval_cube),
    "archive-fields": (_archive_fields_meta, _archive_fields_cube),
    "real-field": (_real_field_meta, _real_field_cube),
    "jwst-euclid": (_jwst_euclid_meta, _jwst_euclid_cube),
    "nexus-field": (_nexus_field_meta, _nexus_field_cube),
    "psfs": (_psf_meta, _psf_cube),
    "real": (_real_meta, _real_cube),
    "fits": (_fits_meta, _fits_cube),
    "study": (_study_meta, _study_cube),
}


def get_meta(collection: str, params: dict[str, str]) -> dict[str, Any]:
    if collection not in _REGISTRY:
        raise ViewerError(404, "unknown collection")
    meta = _REGISTRY[collection][0](params)
    meta["collection"] = collection
    if any(str(tier.get("key", "")).lower() == "bhr"
           for tier in meta.get("tiers", [])):
        _bhr_fwhm_arcsec(params)
        meta["bhr_fwhm_control"] = {
            "param": BHR_FWHM_PARAM,
            "default_arcsec": float(Config.TARGET_PSF_FWHM_ARCSEC),
            "min_arcsec": 0.0,
            "max_arcsec": BHR_FWHM_MAX_ARCSEC,
            "step_arcsec": 0.001,
        }
    # This is shared metadata rather than collection-specific UI state: the
    # generic Tile viewer is mounted by all routes and must annotate every
    # tile at the same physical/angular receptive-field sizes.
    meta["receptive_fields"] = receptive_field_constants()
    color = color_constants()
    # A collection may move the white point (30·K0) of its images, e.g. a bright FITS file.
    default_asinh = meta.pop("default_asinh", None)
    if isinstance(default_asinh, int | float) and math.isfinite(default_asinh) and default_asinh > 0:
        color["default_asinh"] = float(default_asinh)
    extra_color_bands = meta.pop("extra_color_bands", {})
    if isinstance(extra_color_bands, dict):
        color["bands"].update(extra_color_bands)
    meta["color"] = color
    if meta.get("render_mode"):
        meta["color"]["render_mode"] = meta["render_mode"]
    return meta


def index_of(objects: list[Mapping[str, Any]], object_id: str) -> int:
    """Position of the object whose meta ``id`` is ``object_id`` in a meta's
    ``objects``; :class:`ViewerError` 404 when it is not there."""
    for index, obj in enumerate(objects):
        if str(obj.get("id")) == object_id:
            return index
    raise ViewerError(404, f"unknown object id: {object_id}")


def resolve_index(collection: str, object_id: str,
                  params: dict[str, str]) -> int:
    """Position of the object whose stable meta ``id`` is ``object_id``,
    looked up in the collection's meta built with the same ``params``."""
    if collection not in _REGISTRY:
        raise ViewerError(404, "unknown collection")
    return index_of(_REGISTRY[collection][0](params).get("objects") or [], object_id)


def get_cube(collection: str, index: int, tier: str,
             params: dict[str, str]) -> tuple[np.ndarray, dict[str, Any]]:
    if collection not in _REGISTRY:
        raise ViewerError(404, "unknown collection")
    cube, info = _REGISTRY[collection][1](index, tier, params)
    return np.ascontiguousarray(cube, dtype=np.float32), info


__all__ = [
    "BAND_NAMES",
    "BHR_FWHM_PARAM",
    "ViewerError",
    "celestial_wcs_keywords",
    "color_constants",
    "get_cube",
    "get_meta",
    "index_of",
    "receptive_field_constants",
    "resolve_index",
    "scaled_wcs_keywords",
    "shifted_wcs_keywords",
    "unit_from_header",
]
