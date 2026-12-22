"""Read a training checkpoint: what network it holds, how far it trained, and the network itself.

The weights decide about the shape of the network. How its input was stretched is only known from the
``origin.json`` of the run.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import tensorflow as tf
from tf_keras.models import Model

from euclid_polish.image.wcs import scaled_wcs_header  # noqa: F401  # scripts of the user import it from here
from euclid_polish.training.augmentation import (
    asinh_stretch,
    asinh_stretch_multi_knee,
    inverse_asinh_stretch,
)
from euclid_polish.training.kinds import check_retired, network_kind
from euclid_polish.training.models.common import SINH_STRETCH_CLIP
from euclid_polish.training.models.output_knee import (
    KNEE_BOUNDS_NAME,
    KNEE_MAX_E,
    KNEE_WEIGHT_NAME,
    LEGACY_KNEE_MIN_E,
    knees_from_logits,
    middle_knee,
    stored_bounds,
)
from euclid_polish.training.models.wdsr import SKIP_KERNEL_SIZE, wdsr
from euclid_polish.training.origin import ORIGIN_FILENAME, read_origin
from euclid_polish.training.settings import NetworkSettings
from euclid_polish.visualization.reconstruction import (
    plot_reconstruction,  # noqa: F401  # scripts of the user import it from here
)

# A checkpointed model's weighted layers: ``model/layer_with_weights-N/...``.
_MODEL_LAYER_KEY = re.compile(r"^model/layer_with_weights-(\d+)/")
# The end of the key of every tensor.
_VALUE = "/.ATTRIBUTES/VARIABLE_VALUE"


def _read_latest[T](checkpoint_dir: str, read: Callable[[Any], T]) -> T | None:
    """Apply ``read`` to the reader of the latest checkpoint; None without one that can be read."""
    latest = tf.train.latest_checkpoint(checkpoint_dir)
    if latest is None:
        return None
    try:
        return read(tf.train.load_checkpoint(latest))
    except (tf.errors.OpError, RuntimeError, IndexError, ValueError):       # damaged, or another layout
        return None


def _shapes(checkpoint_dir: str) -> dict[str, list[int]]:
    """The shape of every tensor in the latest checkpoint, by its key."""
    return _read_latest(checkpoint_dir, lambda reader: reader.get_variable_to_shape_map()) or {}


def _is_skip(shape: Sequence[int]) -> bool:
    """Whether this is the shape of a kernel of the skip branch."""
    return len(shape) == 4 and tuple(shape[:2]) == (SKIP_KERNEL_SIZE, SKIP_KERNEL_SIZE)


def infer_checkpoint_nchan_in(checkpoint_dir: str) -> int | None:
    """Return the number of input channels of the network in a checkpoint folder.

    It is the input of the entry convolution, the first layer with weights: Keras numbers them in the order
    of the graph. The skip branch reads the input too, but one band at a time, so its kernels do not count.

    Returns
    -------
    int or None
        None without a readable checkpoint. A checkpoint that does not number its layers gives the smallest
        input of any kernel, which is right up to 25 channels.
    """
    entry: tuple[int, int] | None = None     # (layer, channels)
    channels = []
    for key, shape in _shapes(checkpoint_dir).items():
        if len(shape) != 4 or _is_skip(shape):
            continue
        channels.append(int(shape[2]))
        layer = _MODEL_LAYER_KEY.match(key)
        if layer is not None and (entry is None or int(layer.group(1)) < entry[0]):
            entry = (int(layer.group(1)), int(shape[2]))
    if entry is not None:
        return entry[1]
    return min(channels, default=None)


def infer_checkpoint_num_res_blocks(checkpoint_dir: str) -> int | None:
    """Return the number of residual blocks of the network in a checkpoint folder.

    The layers with weights are the entry convolution, three per block, the output convolution of the trunk,
    the skip convolutions, and the learned output knee if there is one.

    Returns
    -------
    int or None
        None without a readable checkpoint, or if its layers are not those of this network.
    """
    layers: set[int] = set()
    others: set[int] = set()
    has_skip = False
    for key, shape in _shapes(checkpoint_dir).items():
        match = _MODEL_LAYER_KEY.match(key)
        if match is None:
            continue
        layer = int(match.group(1))
        layers.add(layer)
        if _is_skip(shape):
            has_skip = True
            others.add(layer)
        if f"/{KNEE_WEIGHT_NAME}/" in key:
            others.add(layer)
    in_blocks = len(layers - others) - 2
    if not has_skip or in_blocks <= 0 or in_blocks % 3:
        return None
    return in_blocks // 3


def _learned_head(checkpoint_dir: str) -> tuple[np.ndarray, tuple[float, float]] | None:
    """The weights of the learned output knee and its bounds, electrons; None for a network without one."""
    def read(reader: Any) -> tuple[np.ndarray, tuple[float, float]] | None:
        keys = [key for key in reader.get_variable_to_shape_map()
                if key.startswith("model/") and key.endswith(_VALUE)]
        logits = [key for key in keys if key.endswith(f"/{KNEE_WEIGHT_NAME}{_VALUE}")]
        if not logits:
            return None
        stored = [key for key in keys if key.endswith(f"/{KNEE_BOUNDS_NAME}{_VALUE}")]
        bounds = stored_bounds(reader.get_tensor(stored[0])) if stored else (LEGACY_KNEE_MIN_E, KNEE_MAX_E)
        return reader.get_tensor(logits[0]), bounds

    return _read_latest(checkpoint_dir, read)


def infer_checkpoint_learned_output_knee(checkpoint_dir: str) -> tuple[float, ...] | None:
    """Return the learned output knee of every band, electrons; None for a network without them."""
    head = _learned_head(checkpoint_dir)
    if head is None:
        return None
    logits, bounds = head
    return tuple(float(q) for q in knees_from_logits(logits, *bounds))


def infer_checkpoint_learned_knee_bounds(checkpoint_dir: str) -> tuple[float, float] | None:
    """Return the bounds of the learned output knees, electrons; None for a network without them."""
    head = _learned_head(checkpoint_dir)
    return None if head is None else head[1]


#: Sub-folders of a member that hold further checkpoints of the same model.
_TRACK_DIR = re.compile(r"loss_best|last|final|milestones|step_\d+")


def member_search_dirs(checkpoint_dir: str) -> list[str]:
    """Return the folders that may hold the files describing a checkpoint, nearest first.

    A network keeps ``origin.json`` in its root folder, and further checkpoints below it: ``loss_best/``,
    ``last/``, ``final/``, ``milestones/step_*/``. For a folder of any other name that is the folder and its
    parent.
    """
    folder = os.path.abspath(checkpoint_dir)
    dirs = [folder]
    while _TRACK_DIR.fullmatch(os.path.basename(folder)):
        folder = os.path.dirname(folder)
        dirs.append(folder)
    if len(dirs) == 1:
        dirs.append(os.path.dirname(folder))
    return dirs


def _origin_value[T](checkpoint_dir: str, key: str, convert: Callable[[Any], T]) -> T | None:
    """``convert(origin[key])`` from the nearest ``origin.json`` that has ``key``, or None.

    Raises ValueError for a damaged file or value: without its knees a network returns wrong pixels.
    """
    for folder in member_search_dirs(checkpoint_dir):
        value = read_origin(folder).get(key)
        if value is not None:
            try:
                return convert(value)
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(
                    f"{os.path.join(folder, ORIGIN_FILENAME)} records {key}={value!r}, which is no value of "
                    "that setting. Correct the file or restore a copy of it") from error
    return None


def infer_checkpoint_asinh_knee(checkpoint_dir: str) -> float | None:
    """Return the knee of a POLISH checkpoint, electrons; None if it is not recorded.

    It describes the input, not the weights, so only ``origin.json`` knows it. Networks without a record
    have the default knee of the bands.
    """
    return _origin_value(checkpoint_dir, "asinh_knee", float)


def infer_checkpoint_asinh_knees(checkpoint_dir: str) -> tuple[float, ...] | None:
    """Return the input knees of a EuclidPOLISH checkpoint, electrons; None for POLISH."""
    return _origin_value(checkpoint_dir, "asinh_knees", lambda knees: tuple(float(q) for q in knees)) or None


def infer_checkpoint_output_knee_start(checkpoint_dir: str) -> float | None:
    """Return where the learned output knees started, electrons; None if it is not recorded."""
    return _origin_value(checkpoint_dir, "learned_output_knee", lambda head: head.get("init_e"))


def refuse_starless(checkpoint_dir: str) -> None:
    """Raise a :class:`~euclid_polish.training.kinds.RetiredError` for a network that was trained to remove
    the stars, which only its ``origin.json`` says."""
    check_retired("starless", _origin_value(checkpoint_dir, "starless", bool))


def infer_checkpoint_artifact_mask(checkpoint_dir: str) -> str | None:
    """Return the version of the NISP artifact mask on the training input; None if it was not masked."""
    return _origin_value(checkpoint_dir, "nisp_artefacts_input_version", str)


def checkpoint_step(checkpoint_dir: str) -> int | None:
    """Return the training step of the latest checkpoint; None without one that records it."""
    return _read_latest(checkpoint_dir, lambda reader: int(reader.get_tensor(f"step{_VALUE}")))


def infer_checkpoint_nchan_out(checkpoint_dir: str, scale: int, nchan_in: int) -> int | None:
    """Return the number of output bands of the network in a checkpoint folder.

    The kernels of the skip branch tell it. A single one reads all ``nchan_in`` channels and has
    ``nchan_out * scale**2`` outputs. Otherwise there is one per band, which reads that band at each of ``K``
    knees, and ``nchan_in = K * nchan_out``.

    Returns
    -------
    int or None
        None without a readable checkpoint, or if it has no such kernel.
    """
    kernels = {(int(shape[2]), int(shape[3])) for shape in _shapes(checkpoint_dir).values()
               if _is_skip(shape)}
    for inputs, outputs in kernels:
        if inputs == nchan_in:
            return outputs // scale ** 2
    for knees, outputs in kernels:
        if outputs == scale ** 2 and nchan_in % knees == 0:
            return nchan_in // knees
    return None


def load_model_from_checkpoint(checkpoint_dir: str, scale: int,
                               num_res_blocks: int = NetworkSettings.num_res_blocks) -> Model:
    """Build the network of a checkpoint folder and restore its weights.

    Depth, channels and the bounds of the learned knees come from the checkpoint, because a network of
    another shape would keep random weights where the checkpoint has none.

    Parameters
    ----------
    checkpoint_dir : str
        The folder.
    scale : int
        Output pixels per input pixel along each axis.
    num_res_blocks : int
        Depth for a checkpoint that does not tell its own.

    Raises
    ------
    FileNotFoundError
        If the folder holds no checkpoint.
    ValueError
        If the network is neither POLISH nor EuclidPOLISH.
    """
    latest = tf.train.latest_checkpoint(checkpoint_dir)
    if latest is None:
        raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")
    nchan_in = infer_checkpoint_nchan_in(checkpoint_dir) or 1
    nchan_out = infer_checkpoint_nchan_out(checkpoint_dir, scale=scale, nchan_in=nchan_in) or nchan_in
    blocks = infer_checkpoint_num_res_blocks(checkpoint_dir) or num_res_blocks
    if blocks != num_res_blocks:
        print(f"  note: checkpoint has num_res_blocks={blocks} "
              f"(requested {num_res_blocks}); using the checkpoint's.")

    learned = infer_checkpoint_learned_output_knee(checkpoint_dir)
    # A POLISH with one output band may read more bands than it returns.
    input_knees = 1 if learned is None and nchan_out == 1 else nchan_in // nchan_out
    network_kind(input_knees, learned_output_knee=learned is not None)
    bounds = infer_checkpoint_learned_knee_bounds(checkpoint_dir)
    # The restored weights replace the start of the knee.
    head = ({} if bounds is None else
            {"learned_output_knee": middle_knee(*bounds), "learned_knee_bounds": bounds})
    model = wdsr(scale=scale, num_res_blocks=blocks, nchan_in=nchan_in, nchan_out=nchan_out,
                 input_knees=input_knees, **head)
    tf.train.Checkpoint(model=model).restore(latest).expect_partial()
    knees = ("" if learned is None else
             ", learned output knees " + "/".join(f"{q:.3g}" for q in learned) + " e⁻")
    print(f"Model restored from checkpoint at {latest} "
          f"(nchan_in={nchan_in}, nchan_out={nchan_out}{knees}).")
    return model


def _model_input(model: Model, lr_input: str | np.ndarray, n_knees: int) -> np.ndarray:
    """The bands ``(H, W, C)`` that the network reads, electrons.

    ``lr_input`` is an array, or the path of a ``.npy`` file, with or without a band axis. VIS is its first
    band, so a network of VIS alone reads the first one.
    """
    if isinstance(lr_input, str):
        if not lr_input.endswith(".npy"):
            raise ValueError(f"Unsupported file format: {lr_input}. "
                             "Inputs must be .npy in raw electron units.")
        lr_input = np.load(lr_input)
    lr = np.asarray(lr_input, dtype=np.float32)
    if lr.ndim not in (2, 3):
        raise ValueError(f"reconstruct(): expected 2D or 3D input, got shape {lr.shape}")
    if lr.ndim == 2:
        lr = lr[:, :, None]
    n_in = int(model.input_shape[-1]) // n_knees
    if lr.shape[-1] < n_in:
        raise ValueError(f"reconstruct(): model expects {n_in} input channels but the LR input has only "
                         f"{lr.shape[-1]}")
    return lr[..., :n_in]


def _run(model: Model, stretched: tf.Tensor) -> np.ndarray:
    """The output of the network for one image."""
    return model(tf.expand_dims(stretched, axis=0))[0].numpy().astype(np.float32)


def reconstruct(
    model: Model,
    lr_input: str | np.ndarray,
    *,
    knee: float | None = None,
    knees: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Super-resolve one LR image.

    The input is stretched as the network was trained. The output of POLISH is clipped and stretched back;
    that of EuclidPOLISH is in electrons already.

    Parameters
    ----------
    model : tf.keras.Model
        Trained WDSR network.
    lr_input : str or ndarray, electrons
        An array, or the path of a ``.npy`` file.
    knee : float, optional
        Electrons. The knee of POLISH. ``None``: the default of the bands, 100 e⁻.
    knees : sequence of float, optional
        Electrons. The input knees of EuclidPOLISH.

    Returns
    -------
    lr_data : ndarray, shape (H, W), electrons
        The first band of the input, VIS.
    sr_data : ndarray, shape (H', W', C) or (H', W'), electrons
        Without a band axis for a POLISH network with one output band.
    """
    lr = _model_input(model, lr_input, len(knees) if knees else 1)
    if knees:
        # The last layer, the learned output knee, returns electrons.
        return lr[..., 0], _run(model, asinh_stretch_multi_knee(tf.constant(lr), knees))

    stretched = _run(model, asinh_stretch(tf.constant(lr), knee))
    # A guard against an untrained network: sinh(20) is about 2.4e8, above any real source, and finite.
    stretched = np.clip(stretched, -SINH_STRETCH_CLIP, SINH_STRETCH_CLIP)
    sr = inverse_asinh_stretch(tf.constant(stretched), knee).numpy().astype(np.float32)
    return lr[..., 0], sr[..., 0] if sr.shape[-1] == 1 else sr
