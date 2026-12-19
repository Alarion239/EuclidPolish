"""Build the network a :class:`ModelSpec` describes, and name its weights.

The names do not depend on Keras layer numbering, so weights can move between a TensorFlow checkpoint, an
exported folder and a network by name.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow_probability.python.layers.weight_norm import WeightNorm
from tf_keras.models import Model

from euclid_polish.inference.spec import ModelSpec
from euclid_polish.training.models.output_knee import LearnedOutputKnee, middle_knee
from euclid_polish.training.models.wdsr import wdsr

_BLOCK_CONVS = ("expand", "project", "conv")
_SKIP_BAND = re.compile(r"conv2d_skip_band_(\d+)_scale_\d+")

#: Weights of a convolution, by attribute path on its weight-norm wrapper.
CONV_WEIGHTS = {"direction": "v", "gain": "g", "bias": "layer/bias"}
#: Weights of the learned output knee, by attribute path on its layer.
KNEE_WEIGHTS = {"logit": "output_knee_logit", "bounds_e": "output_knee_bounds_e"}


def build_network(spec: ModelSpec) -> Model:
    """Build the network of ``spec`` with random weights.

    It maps the stretched input ``(1, H, W, knees * C_in)`` to ``(1, scale * H, scale * W, C)``.
    """
    heads = spec.output == "heads"
    knees = len(spec.knees_e)
    learned = {}
    if spec.learned_knee_bounds_e is not None:
        learned = {"learned_output_knee": middle_knee(*spec.learned_knee_bounds_e),
                   "learned_knee_bounds": spec.learned_knee_bounds_e}
    return wdsr(
        scale=spec.scale,
        num_filters=spec.num_filters,
        num_res_blocks=spec.num_res_blocks,
        res_block_expansion=spec.expansion,
        nchan_in=len(spec.bands_in) * knees,
        nchan_out=len(spec.bands_out) * (knees if heads else 1),
        input_knees=1 if heads else knees,
        # The gains come from the stored weights, so the check for uninitialized ones is not needed.
        eager_weight_norm_init=True,
        **learned,
    )


def named_layers(network: Model) -> dict[str, Any]:
    """Return the layers of ``network`` that have weights, by stable name, in graph order.

    The names are ``entry``, ``block00/expand``, ``block00/project``, ``block00/conv``, ..., ``main``,
    ``skip`` or ``skip/band0``, ..., and ``output_knee``.
    """
    layers: dict[str, Any] = {}
    trunk: list[Any] = []
    for layer in network.layers:
        if isinstance(layer, LearnedOutputKnee):
            layers["output_knee"] = layer
        elif isinstance(layer, WeightNorm):
            name = layer.layer.name
            band = _SKIP_BAND.fullmatch(name)
            if band:
                layers[f"skip/band{band.group(1)}"] = layer
            elif name.startswith("conv2d_skip_scale_"):
                layers["skip"] = layer
            elif name.startswith("conv2d_main_scale_"):
                layers["main"] = layer
            else:
                # The trunk is a chain, so graph order is block order.
                block, part = divmod(len(trunk) - 1, len(_BLOCK_CONVS))
                layers[f"block{block:02d}/{_BLOCK_CONVS[part]}" if trunk else "entry"] = layer
                trunk.append(layer)
    return layers


def weight_paths(layer: Any) -> Mapping[str, str]:
    """Return the weight names of a layer from :func:`named_layers` and their attribute paths."""
    return KNEE_WEIGHTS if isinstance(layer, LearnedOutputKnee) else CONV_WEIGHTS


def named_variables(network: Model) -> dict[str, tf.Variable]:
    """Return the weights of ``network`` by stable name, such as ``"block03/conv/gain"``."""
    variables = {}
    for layer_name, layer in named_layers(network).items():
        for weight, path in weight_paths(layer).items():
            value = layer
            for attribute in path.split("/"):
                value = getattr(value, attribute)
            variables[f"{layer_name}/{weight}"] = value
    return variables


def assign_weights(network: Model, weights: Mapping[str, np.ndarray], source: str) -> None:
    """Copy ``weights`` into ``network``, which must need exactly these names and shapes.

    Parameters
    ----------
    network : Model
        From :func:`build_network`.
    weights : mapping of str to ndarray
        By the names of :func:`named_variables`.
    source : str
        Where the weights come from, for the error message.

    Raises
    ------
    ValueError
        If a weight is missing, left over or has another shape.
    """
    variables = named_variables(network)
    problems = [f"missing {name}" for name in variables if name not in weights]
    problems += [f"unexpected {name}" for name in weights if name not in variables]
    problems += [f"{name} has shape {weights[name].shape}, the network needs {tuple(variable.shape)}"
                 for name, variable in variables.items()
                 if name in weights and weights[name].shape != tuple(variable.shape)]
    if problems:
        more = f" and {len(problems) - 5} more" if len(problems) > 5 else ""
        raise ValueError(f"{source} does not fit its model spec: {'; '.join(problems[:5])}{more}")
    for name, variable in variables.items():
        variable.assign(weights[name])
