"""Read a TensorFlow training checkpoint: its :class:`ModelSpec` and its weights.

A checkpoint folder written by the library holds ``polish.json``. One without it is described by its
tensor shapes and by the ``origin.json`` that the training script writes into the member folder.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from tf_keras.models import Model

from euclid_polish.config import Config
from euclid_polish.inference.network import named_layers, weight_paths
from euclid_polish.inference.spec import SPEC_FILENAME, ModelSpec, read_json_object
from euclid_polish.instrument import EUCLID
from euclid_polish.training.inference import (
    default_head_knee,
    infer_checkpoint_learned_knee_bounds,
    infer_checkpoint_nchan_in,
    infer_checkpoint_nchan_out,
    infer_checkpoint_num_res_blocks,
    member_search_dirs,
)

ORIGIN_FILENAME = "origin.json"
_VALUE = ".ATTRIBUTES/VARIABLE_VALUE"
_SKIP_KERNEL = (5, 5)


def latest_checkpoint(folder: str | Path) -> str:
    """Return the prefix of the checkpoint that ``folder`` serves.

    Raises
    ------
    FileNotFoundError
        If ``folder`` does not exist or holds no TensorFlow checkpoint.
    """
    _require_folder(folder)
    latest = tf.train.latest_checkpoint(str(folder))
    if latest is None:
        raise FileNotFoundError(
            f"no model in {os.path.abspath(folder)}: expected an exported model (polish.json and "
            "weights.npz) or a TensorFlow checkpoint (a file named 'checkpoint' with ckpt-N.index and "
            "ckpt-N.data-*)")
    return latest


def read_model_spec(folder: str | Path) -> ModelSpec:
    """Describe the model in ``folder``.

    ``polish.json`` is used if the folder, or the member folder above a ``loss_best``, ``final`` or
    ``milestones/step_*`` folder, has one. Otherwise the spec is recovered from the checkpoint.

    Parameters
    ----------
    folder : path
        An exported model or a TensorFlow checkpoint folder.

    Returns
    -------
    ModelSpec

    Raises
    ------
    FileNotFoundError
        If ``folder`` holds no model.
    ValueError
        If the checkpoint cannot be described, for example because its ``origin.json`` is missing.
    """
    _require_folder(folder)
    path = _find(folder, SPEC_FILENAME)
    if path is None:
        return _recover_spec(folder)
    return ModelSpec.from_dict(read_json_object(path))


def training_record(folder: str | Path) -> dict[str, Any]:
    """Return what ``origin.json`` records about the training of the model in ``folder``.

    The file is searched in the folder and in the member folder above a ``loss_best``, ``final`` or
    ``milestones/step_*`` folder. :meth:`TrainingRecipe.from_origin
    <euclid_polish.training.recipe.TrainingRecipe.from_origin>` turns the record into settings.

    Returns
    -------
    dict
        Empty if there is no ``origin.json``, as in an exported model.
    """
    path = _find(folder, ORIGIN_FILENAME)
    return {} if path is None else read_json_object(path)


def checkpoint_weights(folder: str | Path, network: Model) -> dict[str, np.ndarray]:
    """Read the weights that ``network`` needs from the checkpoint ``folder`` serves.

    Parameters
    ----------
    folder : path
    network : Model
        Built from the spec of this checkpoint.

    Returns
    -------
    dict of str to ndarray
        By the names of :func:`~euclid_polish.inference.network.named_variables`. A weight the checkpoint
        lacks is left out.

    Raises
    ------
    FileNotFoundError
        If ``folder`` holds no checkpoint.
    ValueError
        If the files of the checkpoint are damaged.
    """
    with _damage_named(folder):
        return _read_weights(tf.train.load_checkpoint(latest_checkpoint(folder)), network)


def _read_weights(reader: Any, network: Model) -> dict[str, np.ndarray]:
    stored = reader.get_variable_to_shape_map()
    weights: dict[str, np.ndarray] = {}
    # Keras numbers the layers that have weights in graph order.
    for number, (layer_name, layer) in enumerate(named_layers(network).items()):
        prefix = f"model/layer_with_weights-{number}"
        for weight, attribute in weight_paths(layer).items():
            key = f"{prefix}/{attribute}/{_VALUE}"
            if key in stored:
                weights[f"{layer_name}/{weight}"] = reader.get_tensor(key)
        flag = f"{prefix}/initialized/{_VALUE}"
        if flag in stored and not reader.get_tensor(flag):
            # Saved before its first call: weight norm then starts from the norm of the direction.
            direction = weights[f"{layer_name}/direction"]
            norm = tf.sqrt(tf.reduce_sum(tf.square(direction), axis=(0, 1, 2)))
            weights[f"{layer_name}/gain"] = norm.numpy()
    if "output_knee" in named_layers(network):
        # Older heads did not store their bounds; the spec has them, and so has the network built from it.
        bounds = named_layers(network)["output_knee"].output_knee_bounds_e.numpy()
        weights.setdefault("output_knee/bounds_e", bounds)
    return weights


@contextmanager
def _damage_named(folder: str | Path) -> Iterator[None]:
    """Turn what TensorFlow raises for a damaged checkpoint into a ValueError that names the folder."""
    try:
        yield
    except (IndexError, RuntimeError, tf.errors.OpError) as error:
        raise ValueError(f"{folder}: the files of the checkpoint are damaged or incomplete: "
                         f"{error}") from error


def _require_folder(folder: str | Path) -> None:
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"no model folder at {os.path.abspath(folder)}")


def _find(folder: str | Path, filename: str) -> Path | None:
    """Return ``filename`` from the folder itself or from the member folder above it."""
    paths = [Path(d) / filename for d in member_search_dirs(str(folder))]
    return next((path for path in paths if path.is_file()), None)


def _recover_spec(folder: str | Path) -> ModelSpec:
    """Describe a checkpoint without ``polish.json``."""
    with _damage_named(folder):
        shapes = tf.train.load_checkpoint(latest_checkpoint(folder)).get_variable_to_shape_map()
    directory = str(folder)
    nchan_in = infer_checkpoint_nchan_in(directory)
    num_res_blocks = infer_checkpoint_num_res_blocks(directory)
    entry = shapes.get(f"model/layer_with_weights-0/v/{_VALUE}")
    widened = shapes.get(f"model/layer_with_weights-1/v/{_VALUE}")
    if nchan_in is None or num_res_blocks is None or entry is None or widened is None:
        raise ValueError(f"{folder} holds a checkpoint of another network: no WDSR layers found")
    scale = _scale(shapes, nchan_in)
    nchan_out = infer_checkpoint_nchan_out(directory, scale=scale, nchan_in=nchan_in)
    if nchan_out is None:
        raise ValueError(f"{folder}: the number of output bands cannot be read from its skip convolutions")

    origin = training_record(folder)
    bounds = infer_checkpoint_learned_knee_bounds(directory)
    knees = _input_knees(folder, origin, nchan_in, nchan_out, learned=bounds is not None)
    output, output_knee = _output(folder, origin, knees, nchan_in, nchan_out, learned=bounds is not None)
    bands = _band_names(folder, nchan_in // len(knees))
    fwhm = origin.get("target_psf_fwhm_arcsec")
    return ModelSpec(
        bands_in=bands,
        bands_out=bands[:nchan_out // len(knees) if output == "heads" else nchan_out],
        num_res_blocks=num_res_blocks,
        scale=scale,
        num_filters=int(entry[3]),
        expansion=int(widened[3]) // int(entry[3]),
        knees_e=knees,
        output=output,
        output_knee_e=output_knee,
        learned_knee_bounds_e=bounds,
        pixel_scale_arcsec=EUCLID.lr_scale_arcsec,
        zeropoints_ab=tuple(EUCLID[band].sim_zeropoint_e for band in bands),
        zeropoints_assumed=True,
        artifact_mask=origin.get("nisp_artefacts_input_version"),
        target_fwhm_arcsec=None if fwhm is None else float(fwhm),
    )


def _scale(shapes: Mapping[str, list[int]], nchan_in: int) -> int:
    """Upscaling factor: a skip convolution of one band has ``scale**2`` outputs. The single skip convolution
    of older networks does not tell; those were all built for a factor of two."""
    for shape in shapes.values():
        if len(shape) == 4 and tuple(shape[:2]) == _SKIP_KERNEL and shape[2] < nchan_in:
            return math.isqrt(int(shape[3]))
    return EUCLID.rebin


def _input_knees(folder: str | Path, origin: Mapping[str, Any], nchan_in: int, nchan_out: int,
                 *, learned: bool) -> tuple[float, ...]:
    recorded = origin.get("asinh_knees")
    if recorded:
        if nchan_in % len(recorded):
            raise ValueError(f"{folder}: {nchan_in} input channels do not divide into the "
                             f"{len(recorded)} knees of {ORIGIN_FILENAME}")
        return tuple(float(q) for q in recorded)
    if learned or 1 < nchan_out < nchan_in or nchan_in > len(EUCLID.bands):
        raise ValueError(
            f"{folder} holds a network with several input knees ({nchan_in} input channels), which only "
            f"{ORIGIN_FILENAME} records (key 'asinh_knees'). Searched for it in "
            f"{', '.join(member_search_dirs(str(folder)))}. Copy it from the training folder")
    knee = origin.get("asinh_knee")
    return (float(Config.STRETCH_SCALE_E if knee is None else knee),)


def _output(folder: str | Path, origin: Mapping[str, Any], knees: tuple[float, ...], nchan_in: int,
            nchan_out: int, *, learned: bool) -> tuple[str, float | None]:
    """Return ``ModelSpec.output`` and ``ModelSpec.output_knee_e``."""
    if learned:
        return "electrons", None
    if origin.get("output_knee") is not None:
        return "stretched", float(origin["output_knee"])
    if len(knees) == 1:
        return "stretched", knees[0]
    if nchan_out == nchan_in:
        return "heads", default_head_knee(knees)
    raise ValueError(f"{folder}: the network returns one image at a fixed knee, but {ORIGIN_FILENAME} "
                     "has no 'output_knee'")


def _band_names(folder: str | Path, count: int) -> tuple[str, ...]:
    if count > len(EUCLID.bands):
        raise ValueError(f"{folder}: the network reads {count} bands, more than the {len(EUCLID.bands)} of "
                         f"Euclid; name them in {SPEC_FILENAME}")
    return EUCLID.band_names[:count]
