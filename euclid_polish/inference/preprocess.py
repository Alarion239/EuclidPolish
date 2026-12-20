"""Bring an input image into the state the training input was in."""

from __future__ import annotations

import numpy as np

from euclid_polish.inference.spec import ModelSpec
from euclid_polish.instrument import EUCLID
from euclid_polish.sky.observation import nisp_artefacts

#: The channels :func:`~euclid_polish.sky.observation.nisp_artefacts.mask_field` works on.
MASK_BANDS = EUCLID.band_names


def check_artifact_mask(spec: ModelSpec) -> None:
    """Raise ValueError if ``spec`` asks for an artifact mask this library cannot apply."""
    if spec.artifact_mask is None:
        return
    if spec.artifact_mask != nisp_artefacts.INPUT_VERSION:
        raise ValueError(f"the model was trained with artifact mask {spec.artifact_mask!r}, but this version "
                         f"of euclid_polish applies {nisp_artefacts.INPUT_VERSION!r}")
    if spec.bands_in != MASK_BANDS:
        raise ValueError(f"the NISP artifact mask needs the input bands {MASK_BANDS}, got {spec.bands_in}")


def prepare_input(cube: np.ndarray, spec: ModelSpec) -> np.ndarray:
    """Set pixels without usable data to 0, the value that training gives them.

    Parameters
    ----------
    cube : ndarray of float32, shape (H, W, C)
        Electrons, bands in the order of ``spec.bands_in``.
    spec : ModelSpec
        If its ``artifact_mask`` is set, NISP artifacts that appear in a single band are set to 0 too.

    Returns
    -------
    ndarray of float32, shape (H, W, C)
        ``cube`` itself if nothing had to change.
    """
    finite = np.isfinite(cube)
    if not finite.all():
        cube = np.where(finite, cube, np.float32(0))
    if spec.artifact_mask is not None:
        cube, _ = nisp_artefacts.mask_field(cube)
    return cube
