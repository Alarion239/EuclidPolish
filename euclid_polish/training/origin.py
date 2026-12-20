"""The files that make a checkpoint folder describe itself.

``origin.json`` records how a network was made: the settings of its run, when, and from which commit.
``polish.json`` (:class:`~euclid_polish.inference.ModelSpec`) says what the network expects and returns.

This module imports without TensorFlow.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from os import PathLike
from pathlib import Path
from types import EllipsisType
from typing import Any

from euclid_polish.config import Config
from euclid_polish.inference.spec import ModelSpec, read_json_object
from euclid_polish.instrument import EUCLID, Instrument
from euclid_polish.provenance.gitinfo import capture_git
from euclid_polish.sky.observation import nisp_artefacts
from euclid_polish.training.recipe import LEARNED_KNEE_BOUNDS_E, TrainingRecipe

ORIGIN_FILENAME = "origin.json"


def write_origin(folder: str | PathLike[str], fields: Mapping[str, Any]) -> Path:
    """Write ``origin.json`` into a checkpoint folder.

    Parameters
    ----------
    folder : path
        An existing checkpoint folder. A file that is already there is replaced.
    fields : mapping
        The content, in the order to write it, usually :meth:`TrainingRecipe.to_origin
        <euclid_polish.training.recipe.TrainingRecipe.to_origin>`. ``created_at`` (now, UTC) and ``commit``
        (the checkout that runs) are filled in when they are missing or ``None``.

    Returns
    -------
    Path
        The file.
    """
    record = dict(fields)
    if record.get("created_at") is None:
        record["created_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    if record.get("commit") is None:
        record["commit"] = (capture_git() or {}).get("short")
    path = Path(folder) / ORIGIN_FILENAME
    # The text is made first: a value that JSON cannot hold must not leave half a file.
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


def read_origin(folder: str | PathLike[str]) -> dict[str, Any]:
    """Read ``origin.json`` from a checkpoint folder; ``{}`` if there is none.

    Raises
    ------
    ValueError
        If the file does not hold a JSON object.
    OSError
        If the file exists but cannot be read.
    """
    path = Path(folder) / ORIGIN_FILENAME
    try:
        return read_json_object(path)
    except FileNotFoundError:
        return {}


def write_model_spec(folder: str | PathLike[str], recipe: TrainingRecipe, *, instrument: Instrument = EUCLID,
                     learned_knee_bounds: tuple[float, float] = LEARNED_KNEE_BOUNDS_E,
                     target_fwhm_arcsec: float | None | EllipsisType = ...) -> Path:
    """Write ``polish.json``, what a network trained with ``recipe`` expects and returns.

    Parameters
    ----------
    folder : path
        An existing checkpoint folder.
    recipe : TrainingRecipe
        The settings of the run. The network settings of a fork have to be those of its source.
    instrument : Instrument
        The bands, in channel order, and the two pixel grids of the training data.
    learned_knee_bounds : (float, float)
        Electrons. Bounds of a learned output knee; a fork keeps those of its source.
    target_fwhm_arcsec : float or None, arcsec
        FWHM of the Gaussian that smooths the training targets, None if it is unknown. Default: that of the
        recipe.

    Returns
    -------
    Path
        The file.
    """
    network = recipe.network
    knees = network.asinh_knees or (network.asinh_knee or Config.STRETCH_SCALE_E,)
    output: dict[str, Any]
    if network.learn_output_knee:
        output = {"output": "electrons", "output_knee_e": None, "learned_knee_bounds_e": learned_knee_bounds}
    elif network.output_knee is not None or len(knees) == 1:
        output = {"output": "stretched", "output_knee_e": network.output_knee or knees[0]}
    else:
        # Of the images the network returns, one per knee, use the one nearest to the default stretch.
        nearest = min(knees, key=lambda knee: abs(math.log(knee / Config.STRETCH_SCALE_E)))
        output = {"output": "heads", "output_knee_e": nearest}
    masked = recipe.observation.nisp_artefacts != "off"
    return ModelSpec(
        bands_in=instrument.band_names,
        bands_out=instrument.band_names,
        num_res_blocks=network.num_res_blocks,
        scale=instrument.rebin,
        knees_e=knees,
        pixel_scale_arcsec=instrument.lr_scale_arcsec,
        zeropoints_ab=tuple(band.sim_zeropoint_e for band in instrument.bands),
        artifact_mask=nisp_artefacts.INPUT_VERSION if masked else None,
        target_fwhm_arcsec=(recipe.scene.target_psf_fwhm_arcsec if target_fwhm_arcsec is ...
                            else target_fwhm_arcsec),
        **output).save(Path(folder))
