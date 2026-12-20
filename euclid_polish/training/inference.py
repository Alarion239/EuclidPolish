"""
Inference / reconstruction module for EuclidPolish.

Provides utilities for applying a trained WDSR model to low-resolution
images and visualizing the results.
"""


import json
import os
import re
from collections.abc import Sequence

import numpy as np
import tensorflow as tf

from euclid_polish.config import Config
from euclid_polish.image.wcs import scaled_wcs_header  # noqa: F401 - re-exported, many callers import it here
from euclid_polish.training.augmentation import (
    asinh_stretch_lr,
    asinh_stretch_multi_knee,
    inverse_asinh_stretch_hr,
)
from euclid_polish.training.kinds import check_retired, network_kind
from euclid_polish.training.models.common import resolve_single
from euclid_polish.training.models.output_knee import (
    KNEE_BOUNDS_NAME,
    KNEE_MAX_E,
    KNEE_WEIGHT_NAME,
    LEGACY_KNEE_MIN_E,
    knees_from_logits,
    middle_knee,
    stored_bounds,
)
from euclid_polish.training.models.wdsr import wdsr

# plot_reconstruction now lives in the visualization layer; re-exported here so
# ``from euclid_polish.training.inference import plot_reconstruction`` keeps working.
from euclid_polish.visualization.reconstruction import plot_reconstruction  # noqa: F401

# A checkpointed model's weighted layers: ``model/layer_with_weights-N/...``.
_MODEL_LAYER_KEY = re.compile(r"^model/layer_with_weights-(\d+)/")


def infer_checkpoint_nchan_in(
    checkpoint_dir: str, skip_kernel_size: int = 5,
) -> int | None:
    """Number of LR input channels a saved checkpoint's model expects, or None.

    The checkpoint *is* the source of truth for the architecture — a legacy
    VIS-only run saved a 1-channel WDSR (the retired ``ckpt/wdsr-vis``), an
    ensemble member a 4-channel one (``4·K`` for a ``K``-knee member). We read
    it straight from the stored weight shapes: the LR channel count is the
    in-channel dim of the entry conv, the model's first weighted layer (Keras
    numbers ``layer_with_weights-N`` in topological order, and every other
    trunk conv sits downstream of the entry conv). The
    ``skip_kernel_size``-sided skip-branch kernels are excluded — they also
    read the input, but a per-band skip conv's in-dim is 1 (or K), not
    ``nchan_in``. Only the entry conv works for every knee count: the body
    kernels' in-dims (``int(0.8 · num_filters)`` = 25, ``num_filters`` = 32
    at the default width) collide with or undercut ``4·K`` from ``K`` = 7 on.

    A checkpoint without the ``model/layer_with_weights-N`` layout falls back
    to the minimum in-dim over the non-skip 4-D kernels (exact while
    ``nchan_in`` ≤ 25). Returns None if no checkpoint or the shapes can't be
    read (caller falls back to its explicit value)."""
    latest = tf.train.latest_checkpoint(checkpoint_dir)
    if latest is None:
        return None
    try:
        reader = tf.train.load_checkpoint(latest)
        shapes = reader.get_variable_to_shape_map()
    except Exception:    # pragma: no cover — unreadable ckpt → caller default
        return None
    entry: tuple[int, int] | None = None     # (layer index, in-dim)
    in_dims = []
    for key, shp in shapes.items():
        if len(shp) != 4 or (shp[0] == skip_kernel_size and shp[1] == skip_kernel_size):
            continue
        in_dims.append(int(shp[2]))
        m = _MODEL_LAYER_KEY.match(key)
        if m is not None and (entry is None or int(m.group(1)) < entry[0]):
            entry = (int(m.group(1)), int(shp[2]))
    if entry is not None:
        return entry[1]
    return min(in_dims) if in_dims else None


def infer_checkpoint_num_res_blocks(checkpoint_dir: str,
                                    skip_kernel_size: int = 5) -> int | None:
    """Trunk depth (``num_res_blocks``) a saved checkpoint's model has, or None.

    WDSR's weighted layers are: 1 entry conv + 3 convs per res block + 1
    main-branch output conv + the skip conv(s) (and, when present, the
    learned output knee, which is not counted) — and the skip convs are the
    only ``skip_kernel_size``-sided kernels in the model. Counting the
    distinct ``layer_with_weights-N`` indices under the checkpoint's
    ``model/`` prefix (which excludes optimizer slot duplicates) therefore
    gives ``L = 3·B + 2 + n_skip`` → ``B = (L - 2 - n_skip) / 3``.

    This is what lets members of DIFFERENT depths coexist in one ensemble:
    every load path asks the checkpoint how deep it is instead of trusting a
    global default. Returns None when there is no checkpoint, it is
    unreadable, or the layer count doesn't match the WDSR layout.
    """
    latest = tf.train.latest_checkpoint(checkpoint_dir)
    if latest is None:
        return None
    try:
        reader = tf.train.load_checkpoint(latest)
        shapes = reader.get_variable_to_shape_map()
    except Exception:    # pragma: no cover — unreadable ckpt → caller default
        return None
    layers: set[int] = set()
    skip_layers: set[int] = set()
    head_layers: set[int] = set()
    for key, shp in shapes.items():
        m = _MODEL_LAYER_KEY.match(key)
        if m is None:
            continue
        idx = int(m.group(1))
        layers.add(idx)
        if (len(shp) == 4 and shp[0] == skip_kernel_size
                and shp[1] == skip_kernel_size):
            skip_layers.add(idx)
        if f"/{KNEE_WEIGHT_NAME}/" in key:
            head_layers.add(idx)        # the learned output knee: not a conv
    if not layers or not skip_layers:
        return None
    trunk = len(layers - head_layers) - 2 - len(skip_layers)
    if trunk <= 0 or trunk % 3:
        return None
    return trunk // 3


def _learned_head(checkpoint_dir: str) -> tuple[np.ndarray, tuple[float, float]] | None:
    """``(logits, (min_e, max_e))`` of a checkpoint's learned output head, or
    ``None`` without one. A head saved before its bounds were stored in it
    has the legacy 0.1…10⁴ e⁻ bounds."""
    latest = tf.train.latest_checkpoint(checkpoint_dir)
    if latest is None:
        return None
    suffix = "/.ATTRIBUTES/VARIABLE_VALUE"
    try:
        reader = tf.train.load_checkpoint(latest)
        keys = [key for key in reader.get_variable_to_shape_map()
                if key.startswith("model/") and key.endswith(suffix)]
        logits = [k for k in keys if k.endswith(f"/{KNEE_WEIGHT_NAME}{suffix}")]
        if not logits:
            return None
        stored = [k for k in keys if k.endswith(f"/{KNEE_BOUNDS_NAME}{suffix}")]
        bounds = ((LEGACY_KNEE_MIN_E, KNEE_MAX_E) if not stored else
                  stored_bounds(reader.get_tensor(stored[0])))
        return reader.get_tensor(logits[0]), bounds
    except Exception:    # pragma: no cover — unreadable ckpt → no head
        return None


def infer_checkpoint_learned_output_knee(checkpoint_dir: str) -> tuple[float, ...] | None:
    """The per-band learned output knees (e⁻) a checkpoint's model carries,
    or ``None`` for a model without the learned head. Like depth, this is
    read from the checkpoint itself: the head changes the layer graph and the
    meaning of the output (electrons instead of asinh)."""
    head = _learned_head(checkpoint_dir)
    if head is None:
        return None
    logits, bounds = head
    return tuple(float(q) for q in knees_from_logits(logits, *bounds))


def infer_checkpoint_learned_knee_bounds(checkpoint_dir: str) -> tuple[float, float] | None:
    """The ``(min, max)`` electrons a checkpoint's learned output knee is
    bounded to, or ``None`` for a model without the learned head."""
    head = _learned_head(checkpoint_dir)
    return None if head is None else head[1]


#: Sub-folders of a member that hold further checkpoints of the same model.
_TRACK_DIR = re.compile(r"loss_best|final|milestones|step_\d+")


def member_search_dirs(checkpoint_dir: str) -> list[str]:
    """Folders that may hold the files describing a checkpoint, nearest first.

    A member keeps ``origin.json`` in its root, while its other checkpoints
    sit below it (``loss_best/``, ``final/``, ``milestones/step_*/``). The
    search climbs through those folders to the root; a checkpoint folder of
    any other name is followed by its parent only.
    """
    folder = os.path.abspath(checkpoint_dir)
    dirs = [folder]
    while _TRACK_DIR.fullmatch(os.path.basename(folder)):
        folder = os.path.dirname(folder)
        dirs.append(folder)
    if len(dirs) == 1:
        dirs.append(os.path.dirname(folder))
    return dirs


def _origin_value(checkpoint_dir: str, key: str, convert):
    """``convert(origin[key])`` from the nearest ``origin.json`` that records
    ``key``, or ``None``."""
    for folder in member_search_dirs(checkpoint_dir):
        try:
            with open(os.path.join(folder, "origin.json")) as f:
                value = json.load(f).get(key)
            if value is not None:
                return convert(value)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return None


def infer_checkpoint_asinh_knee(checkpoint_dir: str) -> float | None:
    """The asinh knee (electrons) a POLISH checkpoint trained under,
    read from its ``origin.json`` (see :func:`member_search_dirs`). Unlike
    depth, the knee can't be introspected from weights — it's a normalization
    of the *inputs*, recorded only in the sidecar. ``None`` when there is no
    sidecar or no ``asinh_knee`` field → the caller falls back to the per-band
    config default (100 e⁻), which is what every pre-knob member trained under.
    """
    return _origin_value(checkpoint_dir, "asinh_knee", float)


def infer_checkpoint_asinh_knees(checkpoint_dir: str) -> tuple[float, ...] | None:
    """The input knees a EuclidPOLISH checkpoint trained under (``asinh_knees``
    in its ``origin.json``, found as for the single knee); ``None`` for
    POLISH."""
    return _origin_value(checkpoint_dir, "asinh_knees",
                         lambda knees: tuple(float(q) for q in knees)) or None


def infer_checkpoint_output_knee_start(checkpoint_dir: str) -> float | None:
    """Where the learned output knees of EuclidPOLISH started, electrons
    (``learned_output_knee`` in its ``origin.json``); ``None`` if it is not
    recorded."""
    return _origin_value(checkpoint_dir, "learned_output_knee", lambda head: head.get("init_e"))


def refuse_starless(checkpoint_dir: str) -> None:
    """Raise a :class:`~euclid_polish.training.kinds.RetiredError` for a network that was trained to remove
    the stars, which only its ``origin.json`` says."""
    check_retired("starless", _origin_value(checkpoint_dir, "starless", bool))


def infer_checkpoint_artifact_mask(checkpoint_dir: str) -> str | None:
    """Version of the NISP artifact mask that the training input of a member
    went through (``nisp_artefacts_input_version`` in its ``origin.json``);
    ``None`` without one."""
    return _origin_value(checkpoint_dir, "nisp_artefacts_input_version", str)


def checkpoint_step(checkpoint_dir: str) -> int | None:
    """The persisted ``ckpt.step`` of the latest checkpoint, or ``None``.

    Reads the step variable straight off the checkpoint file (no model
    build) — the authoritative "how far has this member trained" used by
    continue-mode target computation.
    """
    latest = tf.train.latest_checkpoint(checkpoint_dir)
    if latest is None:
        return None
    try:
        reader = tf.train.load_checkpoint(latest)
        return int(reader.get_tensor("step/.ATTRIBUTES/VARIABLE_VALUE"))
    except Exception:            # unreadable / legacy layout → caller decides
        return None


def infer_checkpoint_nchan_out(
    checkpoint_dir: str, scale: int, nchan_in: int,
    skip_kernel_size: int = 5,
) -> int | None:
    """Number of SR output channels a saved checkpoint's model emits, or None.

    Discriminates via the skip-branch conv kernels — the only
    ``skip_kernel_size``-sided (default 5×5) kernels in the model:

      * dense (legacy) skip — ONE kernel ``(5, 5, nchan_in, nchan_out·scale²)``
        → ``nchan_out = out_dim / scale²``. Covers the historical
        4-in/1-out checkpoints and every VIS-only (1→1) model.
      * per-band skip (the 4-band model) — per-band kernels
        ``(5, 5, 1, scale²)`` with ``nchan_in > 1`` → ``nchan_out = nchan_in``.
      * per-band skip over ``K`` knees (a single-image multi-knee member) —
        per-band kernels ``(5, 5, K, scale²)`` → ``nchan_out = nchan_in / K``.

    Returns None if no checkpoint / unreadable / no 5×5 kernel found
    (caller falls back to its default).
    """
    latest = tf.train.latest_checkpoint(checkpoint_dir)
    if latest is None:
        return None
    try:
        reader = tf.train.load_checkpoint(latest)
        shapes = reader.get_variable_to_shape_map()
    except Exception:    # pragma: no cover — unreadable ckpt → caller default
        return None
    skip_kernels = {
        tuple(shp) for shp in shapes.values()
        if len(shp) == 4 and shp[0] == skip_kernel_size
        and shp[1] == skip_kernel_size
    }
    for shp in skip_kernels:
        if shp[2] == nchan_in:                 # dense skip (legacy / 1-ch)
            return int(shp[3] // scale ** 2)
    if any(shp[2] == 1 for shp in skip_kernels):
        return int(nchan_in)                   # per-band skip: out == in
    for shp in skip_kernels:
        knees = int(shp[2])
        if knees > 1 and shp[3] == scale ** 2 and nchan_in % knees == 0:
            return int(nchan_in // knees)      # per-band skip over K knees
    return None


def load_model_from_checkpoint(
    checkpoint_dir: str,
    scale: int,
    num_res_blocks: int = Config.DEFAULT_NUM_RES_BLOCKS,
    nchan_in: int | None = None,
    nchan_out: int | None = None,
):
    """Build a WDSR model and restore weights from a TF checkpoint directory.

    ``nchan_in`` is normally inferred from the checkpoint itself (see
    :func:`infer_checkpoint_nchan_in`), so a VIS-only (1-channel) and a
    standard (4-channel) checkpoint both load correctly with no caller
    changes. An explicitly passed ``nchan_in`` is honoured only when the
    checkpoint can't be introspected; if it disagrees with the checkpoint, the
    checkpoint wins (building a mismatched model would silently leave the input
    layer at random init under ``expect_partial``).
    """
    ckpt_nchan_in = infer_checkpoint_nchan_in(checkpoint_dir)
    if ckpt_nchan_in is not None:
        if nchan_in is not None and nchan_in != ckpt_nchan_in:
            print(f"  note: checkpoint has nchan_in={ckpt_nchan_in} "
                  f"(requested {nchan_in}); using the checkpoint's.")
        nchan_in = ckpt_nchan_in
    if nchan_in is None:
        nchan_in = 1

    # Output channels likewise come from the checkpoint: a 4-band
    # (VIS+NISP → VIS+NISP, per-band skip) model and a legacy 4-in/1-out
    # or VIS-only model all load with no caller changes. The skip-branch
    # structure differs between the two (per-band vs dense), so building
    # the wrong one would mis-restore — the checkpoint wins over any
    # explicitly passed value.
    ckpt_nchan_out = infer_checkpoint_nchan_out(
        checkpoint_dir, scale=scale, nchan_in=nchan_in)
    if ckpt_nchan_out is not None:
        if nchan_out is not None and nchan_out != ckpt_nchan_out:
            print(f"  note: checkpoint has nchan_out={ckpt_nchan_out} "
                  f"(requested {nchan_out}); using the checkpoint's.")
        nchan_out = ckpt_nchan_out
    if nchan_out is None:
        # New-style default: band k in → band k out.
        nchan_out = nchan_in

    # Trunk depth likewise comes from the checkpoint — members of different
    # depths (e.g. 32- and 64-block) coexist in one ensemble, so the caller's
    # value is only a fallback. A depth mismatch would restore a prefix of the
    # trunk and leave the rest at random init under ``expect_partial``.
    ckpt_blocks = infer_checkpoint_num_res_blocks(checkpoint_dir)
    if ckpt_blocks is not None:
        if ckpt_blocks != num_res_blocks:
            print(f"  note: checkpoint has num_res_blocks={ckpt_blocks} "
                  f"(requested {num_res_blocks}); using the checkpoint's.")
        num_res_blocks = ckpt_blocks

    # EuclidPOLISH has a learned output knee and reads every band at K knees
    # (nchan_in = K · nchan_out). A POLISH with one output band may read more
    # bands than it returns; with several, it returns those that it reads.
    # The bounds of the learned knees come from the checkpoint too (older
    # layers: a 0.1 e⁻ floor); the restore below sets the knees.
    learned = infer_checkpoint_learned_output_knee(checkpoint_dir)
    input_knees = 1 if learned is None and nchan_out == 1 else nchan_in // nchan_out
    network_kind(input_knees, learned_output_knee=learned is not None)
    bounds = infer_checkpoint_learned_knee_bounds(checkpoint_dir)
    model = wdsr(
        scale=scale, num_res_blocks=num_res_blocks,
        nchan_in=nchan_in, nchan_out=nchan_out, input_knees=input_knees,
        **({} if bounds is None else
           {"learned_output_knee": middle_knee(*bounds), "learned_knee_bounds": bounds}),
    )
    checkpoint = tf.train.Checkpoint(model=model)
    latest = tf.train.latest_checkpoint(checkpoint_dir)
    if latest is None:
        raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")
    checkpoint.restore(latest).expect_partial()
    head = ("" if learned is None else
            ", learned output knees " + "/".join(f"{q:.3g}" for q in learned) + " e⁻")
    print(f"Model restored from checkpoint at {latest} "
          f"(nchan_in={nchan_in}, nchan_out={nchan_out}{head}).")
    return model


def _model_input(model, lr_input, n_knees: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """``lr_input`` (``.npy`` path or array, electrons) → ``(lr_data,
    lr_for_model)``: the loaded array and its ``(H, W, C)`` bands matched to
    what the model reads (``n_knees`` stretched copies of each band for a
    multi-knee member)."""
    if isinstance(lr_input, str):
        if lr_input.endswith(".npy"):
            lr_data = np.load(lr_input).astype(np.float32)
        else:
            raise ValueError(
                f"Unsupported file format: {lr_input}. "
                "Inputs must be .npy in raw electron units."
            )
    else:
        lr_data = np.asarray(lr_input, dtype=np.float32)

    # Normalize input to a (H, W, C) tensor for the model. Three shapes
    # we accept:
    #   2D (H, W)           — single-channel image
    #   3D (H, W, 1)        — single-channel with an explicit channel axis
    #   3D (H, W, C)        — multi-band cube (e.g. C=4 for VIS+Y_E+J_E+H_E)
    if lr_data.ndim == 2:
        lr_for_model = lr_data[:, :, None]              # → (H, W, 1)
    elif lr_data.ndim == 3:
        lr_for_model = lr_data                          # already (H, W, C)
    else:
        raise ValueError(
            f"reconstruct(): expected 2D or 3D input, got shape {lr_data.shape}"
        )

    # Match the cube to what the model expects. A VIS-only (1-channel) model
    # gets just VIS (channel 0); a 4-channel model gets the full stack. The
    # LR band order is [VIS, Y_E, J_E, H_E] (VIS first), so ``[..., :n_in]``
    # selects the right leading channels for either. Callers can therefore
    # always hand us the full 4-band cube and let the model decide.
    try:
        n_in = int(model.inputs[0].shape[-1]) // max(int(n_knees), 1)
    except (AttributeError, IndexError, TypeError):
        n_in = lr_for_model.shape[-1]
    c = lr_for_model.shape[-1]
    if c > n_in:
        lr_for_model = lr_for_model[..., :n_in]
    elif c < n_in:
        raise ValueError(
            f"reconstruct(): model expects {n_in} input channels but the LR "
            f"input has only {c}"
        )
    return lr_data, lr_for_model


def reconstruct(
    model,
    lr_input,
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
    lr_data, lr_for_model = _model_input(model, lr_input, len(knees) if knees else 1)
    lr_display = lr_data[..., 0] if lr_data.ndim == 3 else lr_data
    if knees:
        stretched = asinh_stretch_multi_knee(tf.constant(lr_for_model), knees)
        # The last layer, the learned output knee, returns electrons.
        return lr_display, resolve_single(model, stretched).numpy().astype(np.float32)

    lr_stretched = asinh_stretch_lr(
        tf.constant(lr_for_model), knee=knee).numpy().astype(np.float32)
    sr_stretched = resolve_single(model, tf.constant(lr_stretched)).numpy().astype(np.float32)
    # A guard against an untrained network: sinh(20) is about 2.4e8, above any real source, and finite.
    sr_stretched = np.clip(sr_stretched, -20.0, 20.0)
    sr_data = inverse_asinh_stretch_hr(
        tf.constant(sr_stretched), knee=knee
    ).numpy().astype(np.float32)
    if sr_data.ndim == 3 and sr_data.shape[-1] == 1:
        sr_data = sr_data[..., 0]
    return lr_display, sr_data
