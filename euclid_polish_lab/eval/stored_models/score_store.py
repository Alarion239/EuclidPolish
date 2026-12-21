"""The stored scores and spectra of the universal models on the test fields.

``<results>/universal/`` holds ``index.json`` (one entry per model and the identity they share), the
per-field curves ``<name>.npz`` and the spectra ``<name>.spectra.json``. Reading never writes.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.io import tolerant
from euclid_polish.training.target_blur import validate_target_fwhm_arcsec
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.eval.knee_psnr import KNEE_GRID_E
from euclid_polish_lab.eval.model_spectra import SCHEMA as MODEL_SPECTRA_SCHEMA
from euclid_polish_lab.eval.stored_models import locations
from euclid_polish_lab.io import fasrc_cache

SCHEMA = 1
INDEX_NAME = "index.json"
#: How many test fields a score covers, from the first on.
N_FIELDS = 100
#: A model's spectra record, beside its curves.
SPECTRA_SUFFIX = ".spectra.json"


def scores_dir() -> str:
    """``<results>/universal`` (not created)."""
    return os.path.join(locations.results_dir(), "universal")


def empty_index(identity: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"schema": SCHEMA, "identity": identity, "models": {}}


def read_scores() -> dict[str, Any]:
    """The scores index ``{schema, identity, models: {name: {fingerprint,
    integrated[4], mean, n_fields, scored_at, seconds, learned_knees,
    served_step}}}``; ``identity`` ``None`` and no models when absent or of
    another schema."""
    data = tolerant.read_json(os.path.join(scores_dir(), INDEX_NAME))
    if not data or data.get("schema") != SCHEMA or not isinstance(data.get("models"), dict):
        return empty_index()
    return data


def test_records_fingerprint(records_dir: str) -> str | None:
    """Size and time of the test records (``dirty_test`` and its ``hr_test`` truth).

    A regenerated test set keeps its name and field count; a sync without
    changes keeps the times. ``None`` while a file is missing."""
    parts = []
    for kind in ("dirty", "hr"):
        try:
            info = os.stat(os.path.join(records_dir, f"{kind}_test.tfrecord"))
        except OSError:
            return None
        parts.append(f"{kind}:{info.st_size}:{info.st_mtime_ns}")
    return "|".join(parts)


def score_identity() -> dict[str, Any]:
    """What a model's score depends on besides its checkpoint: the test fields,
    the test records (``records_fp`` is ``None`` while they are not local), the
    target blur and the knee grid. Cheap: file stats only."""
    return {"records_fp": test_records_fingerprint(fasrc_cache.records_local_dir()),
            "subset": "test",
            "indices": list(range(N_FIELDS)),
            "target_psf_fwhm_arcsec": validate_target_fwhm_arcsec(Config.TARGET_PSF_FWHM_ARCSEC),
            "knees": list(KNEE_GRID_E)}


def identity_matches(stored: dict[str, Any] | None, current: dict[str, Any]) -> bool:
    """Whether scores made under ``stored`` still hold for ``current``: same
    fields, target, knees and test records (records that are not local now
    cannot be checked, so they do not invalidate)."""
    if not isinstance(stored, dict):
        return False
    for key in ("subset", "indices", "target_psf_fwhm_arcsec", "knees"):
        if stored.get(key) != current.get(key):
            return False
    return current.get("records_fp") is None or stored.get("records_fp") == current["records_fp"]


def spectra_path(name: str) -> str:
    """Where a model's spectra record lives (``name`` a member name, already validated)."""
    return os.path.join(scores_dir(), f"{name}{SPECTRA_SUFFIX}")


def read_spectra(name: str) -> dict[str, Any] | None:
    """A model's spectra record (:mod:`~euclid_polish_lab.eval.model_spectra`
    plus its ``fingerprint``, ``identity``, ``served_step`` and
    ``computed_at``); ``None`` when absent or of another schema."""
    data = tolerant.read_json(spectra_path(name))
    if not data or data.get("schema") != MODEL_SPECTRA_SCHEMA:
        return None
    return data


def mean_curve(name: str) -> np.ndarray | None:
    """The field-mean PSNR-vs-knee curve ``(K, C)`` of a scored model, or ``None``."""
    path = os.path.join(scores_dir(), f"{ensemble_registry.member_name(name)}.npz")
    try:
        with np.load(path) as data:
            curves = np.asarray(data["curves"], np.float64)
    except (OSError, KeyError, ValueError):
        return None
    if curves.ndim != 3 or not len(curves):
        return None
    return curves.mean(axis=0)
