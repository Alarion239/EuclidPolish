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

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.web.viewer import (
    archive_samples,
    evaluation,
    field_tiles,
    fits_file,
    jwst_pairs,
    nexus_tiles,
    psf_clusters,
    real_tiles,
    star_cutouts,
    study_fields,
    synthetic_records,
)
from euclid_polish.web.viewer.collection import ViewerError
from euclid_polish.web.viewer.display import (
    BAND_NAMES,
    BHR_FWHM_MAX_ARCSEC,
    BHR_FWHM_PARAM,
    bhr_fwhm_arcsec,
    color_constants,
    receptive_field_constants,
)

_COLLECTIONS = {
    module.COLLECTION.name: module.COLLECTION
    for module in (
        synthetic_records, star_cutouts, evaluation, archive_samples, field_tiles, jwst_pairs,
        nexus_tiles, psf_clusters, real_tiles, fits_file, study_fields,
    )
}


def get_meta(collection: str, params: dict[str, str]) -> dict[str, Any]:
    if collection not in _COLLECTIONS:
        raise ViewerError(404, "unknown collection")
    meta = _COLLECTIONS[collection].meta(params)
    meta["collection"] = collection
    if any(str(tier.get("key", "")).lower() == "bhr"
           for tier in meta.get("tiers", [])):
        bhr_fwhm_arcsec(params)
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
    if collection not in _COLLECTIONS:
        raise ViewerError(404, "unknown collection")
    return index_of(_COLLECTIONS[collection].meta(params).get("objects") or [], object_id)


def get_cube(collection: str, index: int, tier: str,
             params: dict[str, str]) -> tuple[np.ndarray, dict[str, Any]]:
    if collection not in _COLLECTIONS:
        raise ViewerError(404, "unknown collection")
    cube, info = _COLLECTIONS[collection].cube(index, tier, params)
    return np.ascontiguousarray(cube, dtype=np.float32), info


__all__ = [
    "BAND_NAMES",
    "BHR_FWHM_PARAM",
    "ViewerError",
    "color_constants",
    "get_cube",
    "get_meta",
    "index_of",
    "resolve_index",
]
