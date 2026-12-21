"""The collections of the image viewer.

The viewer draws cubes of raw numbers in the browser and asks for them by the name of a collection. Every
collection is one module of :mod:`euclid_polish_lab.web.viewer`, behind the small interface that
:mod:`euclid_polish_lab.web.viewer.collection` describes. This module keeps the list of them and adds what the
viewer needs for each, such as the constants of its colors.

``sky``             records of the training data: LR, clean sky, HR, HR blurred to the training target, SR
``cutouts``         real star cutouts
``evaluation``      objects of the stored evaluation
``archive-fields``  Euclid archive samples of the Synthetic–Real comparison
``real-field``      tiles of a cached real field
``jwst-euclid``     saved JWST × Euclid pairs
``nexus-field``     tiles of a NEXUS field
``psfs``            ePSF clusters
``real``            real tiles of any source, with the SR of every model
``fits``            any FITS file of the Files page
``study``           fields attached to a model study
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish_lab.web.viewer import (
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
from euclid_polish_lab.web.viewer.collection import Collection, Params, Served, ViewerError
from euclid_polish_lab.web.viewer.display import (
    BAND_NAMES,
    BHR_FWHM_MAX_ARCSEC,
    BHR_FWHM_PARAM,
    bhr_fwhm_arcsec,
    color_constants,
    receptive_field_constants,
)

COLLECTIONS: dict[str, Collection] = {
    module.COLLECTION.name: module.COLLECTION
    for module in (
        synthetic_records, star_cutouts, evaluation, archive_samples, field_tiles, jwst_pairs,
        nexus_tiles, psf_clusters, real_tiles, fits_file, study_fields,
    )
}


def _collection(name: str) -> Collection:
    if name not in COLLECTIONS:
        raise ViewerError(404, "unknown collection")
    return COLLECTIONS[name]


def get_meta(collection: str, params: Params) -> dict[str, Any]:
    """What the viewer needs to list a collection: its own meta and the constants that all of them share."""
    meta = _collection(collection).meta(params)
    meta["collection"] = collection
    # Real sky: the viewer matches surface brightness across pixel scales by default.
    meta["real_sky"] = _collection(collection).real_sky
    if any(str(tier.get("key", "")).lower() == "bhr" for tier in meta.get("tiers", [])):
        bhr_fwhm_arcsec(params)
        meta["bhr_fwhm_control"] = {
            "param": BHR_FWHM_PARAM,
            "default_arcsec": float(Config.TARGET_PSF_FWHM_ARCSEC),
            "min_arcsec": 0.0,
            "max_arcsec": BHR_FWHM_MAX_ARCSEC,
            "step_arcsec": 0.001,
        }
    meta["receptive_fields"] = receptive_field_constants()
    color = color_constants()
    # A collection may move the white of its images, e.g. for a bright FITS file.
    default_asinh = meta.pop("default_asinh", None)
    if isinstance(default_asinh, int | float) and math.isfinite(default_asinh) and default_asinh > 0:
        color["default_asinh"] = float(default_asinh)
    color["bands"].update(meta.pop("extra_color_bands", {}))
    if meta.get("render_mode"):
        color["render_mode"] = meta["render_mode"]
    meta["color"] = color
    return meta


def index_of(objects: list[Mapping[str, Any]], object_id: str) -> int:
    """The position of the object with this ``id`` in the ``objects`` of a meta."""
    for index, obj in enumerate(objects):
        if str(obj.get("id")) == object_id:
            return index
    raise ViewerError(404, f"unknown object id: {object_id}")


def resolve_index(collection: str, object_id: str, params: Params) -> int:
    """The position of an object in a collection that is listed with the same ``params``."""
    return index_of(_collection(collection).meta(params).get("objects") or [], object_id)


def get_cube(collection: str, index: int, tier: str, params: Params) -> Served:
    """One tier of one object as a C-ordered float32 cube, with its display facts."""
    cube, info = _collection(collection).cube(index, tier, params)
    if not info["pixscale"] > 0:
        raise ViewerError(415, f"{info.get('label') or tier} has no pixel scale in its file")
    return np.ascontiguousarray(cube, dtype=np.float32), info


__all__ = [
    "BAND_NAMES",
    "BHR_FWHM_PARAM",
    "COLLECTIONS",
    "ViewerError",
    "color_constants",
    "get_cube",
    "get_meta",
    "index_of",
    "resolve_index",
]
