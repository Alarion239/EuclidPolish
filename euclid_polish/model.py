"""The :class:`Model` operator — the public face of a trained checkpoint.

Wraps :func:`~euclid_polish.training.inference.load_model_from_checkpoint`
and :func:`~euclid_polish.training.inference.reconstruct`. ``upsample`` consumes
and produces plain :class:`~euclid_polish.image.Image` objects (the leaf data
atom), so the image layer never needs to import this module.
"""

from __future__ import annotations

import glob as _glob
import os as _os
from collections.abc import Callable, Sequence
from typing import cast

import numpy as np
import tensorflow as tf
from tensorflow.python.data.experimental import AUTOTUNE

from euclid_polish.config import Config
from euclid_polish.image import Image, ImageSet, Role
from euclid_polish.image.tfio import parse_example
from euclid_polish.provenance.checkpoint import model_id_of_checkpoint
from euclid_polish.provenance.defaults import mint_id
from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.records import Stamp
from euclid_polish.sky.observation.noise import pixel_scatter_factor
from euclid_polish.training.augmentation import (
    _augment_multiband,
    add_lr_noise,
    blur_target_tf,
    random_dihedral,
    stretch_pair,
)
from euclid_polish.training.brightness import (
    BRIGHTNESS_KERNEL_PX,
    BRIGHTNESS_SCALES,
    BrightnessConsistency,
    block_noise_factors,
    core_kernel,
)
from euclid_polish.training.equivariance import (
    DEFAULT_MASK as EQUIVARIANCE_DEFAULT_MASK,
)
from euclid_polish.training.equivariance import (
    DEFAULT_RAMP as EQUIVARIANCE_DEFAULT_RAMP,
)
from euclid_polish.training.equivariance import (
    FORM as EQUIVARIANCE_FORM,
)
from euclid_polish.training.equivariance import (
    RealEquivariance,
    load_real_tiles,
    real_crop_dataset,
)
from euclid_polish.training.forward_onthefly import (
    DEFAULT_CROPS_PER_FIELD,
    DEFAULT_ONTHEFLY_HR_CROP_SIZE,
    OnTheFlyForward,
    bright_star_kwargs,
    member_psf_sets,
)
from euclid_polish.training.inference import (
    infer_checkpoint_asinh_knee as _infer_asinh_knee,
)
from euclid_polish.training.inference import (
    infer_checkpoint_asinh_knees as _infer_asinh_knees,
)
from euclid_polish.training.inference import (
    infer_checkpoint_learned_output_knee as _infer_learned_output_knee,
)
from euclid_polish.training.inference import (
    infer_checkpoint_num_res_blocks as _infer_num_res_blocks,
)
from euclid_polish.training.inference import (
    infer_checkpoint_output_knee as _infer_output_knee,
)
from euclid_polish.training.inference import (
    load_model_from_checkpoint as _default_load,
)
from euclid_polish.training.inference import (
    reconstruct as _default_reconstruct,
)
from euclid_polish.training.inference import reconstruct_heads
from euclid_polish.training.isotropy import DEFAULT_KNEE_E as DEFAULT_ISOTROPY_KNEE_E
from euclid_polish.training.isotropy import DEFAULT_SCALES as DEFAULT_ISOTROPY_SCALES
from euclid_polish.training.isotropy import DEFAULT_TOLERANCE as DEFAULT_ISOTROPY_TOLERANCE
from euclid_polish.training.isotropy import MultiScaleIsotropy, canonical_scales
from euclid_polish.training.loss_names import plateau_guard_applies
from euclid_polish.training.losses import (
    KNEE_LOSS_MODES,
    build_loss,
    channel_balanced_loss,
    knee_channel_weights,
    knee_expanded_loss,
    knee_floored_loss,
    knee_stretched_loss,
    knee_subset_loss,
    knee_tilt_weights,
    lupton_loss,
)
from euclid_polish.training.lr_schedule import WarmupCosineDecay
from euclid_polish.training.models.output_knee import learned_knee_bounds, middle_knee
from euclid_polish.training.models.wdsr import initialize_weight_norms
from euclid_polish.training.models.wdsr import wdsr as _wdsr_build
from euclid_polish.training.target_blur import validate_target_fwhm_arcsec
from euclid_polish.training.trainer import Trainer, seed_everything

_HR_SCALE = Config.DEFAULT_PIXEL_SCALE   # 0.05 arcsec/pix


def loss_floor_e(fraction: float, scale: int = 2) -> tuple[float, ...]:
    """Per-band loss-stretch floor (e⁻ per HR pixel) for a ``loss_floor``
    fraction: that fraction of the band's per-pixel sky scatter on the 0.10"
    archive grid (``mer_rms_e`` times the dithered stack's single-pixel
    factor), referred to one HR pixel (``/ scale**2``)."""
    if not fraction >= 0.0:
        raise ValueError(f"loss_floor must be non-negative, got {fraction!r}")
    return tuple(
        float(fraction) * band.mer_rms_e * pixel_scatter_factor(band) / scale ** 2
        for band in (Config.get_band(name) for name in Config.LR_INPUT_BAND_NAMES)
    )


def _checkpoint_exists(checkpoint_dir: str) -> bool:
    """Return True when a TF checkpoint is present in ``checkpoint_dir``."""
    return (
        _os.path.isfile(_os.path.join(checkpoint_dir, "checkpoint"))
        or bool(_glob.glob(_os.path.join(checkpoint_dir, "*.index")))
    )


def member_record_paths(
    lr_path: str,
    hr_path: str,
    *,
    starless: bool,
    forward_onthefly: bool,
) -> tuple[str, str, str]:
    """``(train_hr, valid_lr, valid_hr)`` TFRecord paths for one member.

    Generation writes ``clean_<split>`` (the starless scene, the target of a
    star-erasing member) and ``hr_<split>`` (that scene with its recorded
    stars, the target of a starfull member). Starfull members read ``hr_``
    wherever a record supplies the target. On-the-fly training keeps
    ``clean_train`` because it is the scene the live forward model consumes;
    the forward model then picks the regime's target itself.
    """
    valid_lr_path = lr_path.replace("_train.", "_validate.")
    if valid_lr_path == lr_path:
        raise ValueError(
            "Cannot derive validation path: expected _train. in filename "
            f"(got {lr_path!r})"
        )

    def regime_target(path: str) -> str:
        head, name = _os.path.split(path)
        if starless or not name.startswith("clean_"):
            return path
        return _os.path.join(head, "hr_" + name[len("clean_"):])

    train_hr_path = hr_path if forward_onthefly else regime_target(hr_path)
    valid_hr_path = regime_target(hr_path.replace("_train.", "_validate."))
    return train_hr_path, valid_lr_path, valid_hr_path


class Model:
    """The public face of a trained WDSR checkpoint.

    Parameters
    ----------
    checkpoint_dir : str
        Path to the TF checkpoint directory.
    scale : int
        Super-resolution upscale factor (default 2).
    num_res_blocks : int
        Number of residual blocks (default ``Config.DEFAULT_NUM_RES_BLOCKS``).
    init_weights_from : str, optional
        Checkpoint dir of an EXISTING model this one is forked from. The new
        member is built AS the source — its whole architecture (trunk depth,
        channel counts, skip structure) is introspected from the source
        checkpoint and the weights are copied verbatim. Requires a virgin
        ``checkpoint_dir`` — the trainer then starts at step 0 with a fresh
        optimizer and LR schedule.
    seed : int, optional
        Master RNG seed. When set, the global RNGs are seeded *before* the model
        is built (so weight initialisation is reproducible) and the seed flows
        into :meth:`train`, which records it on a ``Process.training`` provenance
        record. ``None`` (default) keeps the entropy-driven behaviour. See
        :func:`~euclid_polish.training.trainer.seed_everything` for the GPU
        determinism caveat.
    deterministic : bool
        Enable TF op-determinism for bit-exact GPU replay (slower).
    _load_fn, _reconstruct_fn : callable, optional
        Test injection points replacing ``load_model_from_checkpoint`` /
        ``reconstruct``.
    """

    def __init__(
        self,
        checkpoint_dir: str,
        *,
        scale: int = 2,
        num_res_blocks: int = Config.DEFAULT_NUM_RES_BLOCKS,
        seed: int | None = None,
        deterministic: bool = False,
        init_weights_from: str | None = None,
        icnr: bool = False,
        asinh_knee: float | None = None,
        asinh_knees: Sequence[float] | None = None,
        output_knee: float | None = None,
        learn_output_knee: bool = False,
        _load_fn: Callable | None = None,
        _reconstruct_fn: Callable | None = None,
    ) -> None:
        self._checkpoint_dir = checkpoint_dir
        self._scale = scale
        self._num_res_blocks = num_res_blocks
        # Per-member asinh stretch knee (electrons), a diversity knob: the
        # input/output normalization this member trains and infers under.
        # Resolved per branch below (parallels how depth is introspected):
        # a resumed checkpoint / fork source dictates it via its origin.json,
        # a fresh build takes the passed value. ``None`` → per-band config
        # default (100 e⁻), so pre-knob members are bit-identical.
        self._asinh_knee: float | None = asinh_knee
        # Multi-knee member: input and target stretched at EVERY knee and
        # stacked knee-major on the channel axis (4 bands × K knees in and
        # out); the model predicts each knee's image. Architecture-bound (it
        # sets the channel count), so a resume/fork reads it from origin.json.
        if asinh_knee is not None and asinh_knees:
            raise ValueError("pass asinh_knee (one knee) or asinh_knees, not both")
        self._asinh_knees: tuple[float, ...] | None = (
            tuple(float(q) for q in asinh_knees) if asinh_knees else None)
        # Single-image multi-knee member: it reads every knee but outputs ONE
        # image, stretched at ``output_knee``, scored at every knee.
        if output_knee is not None and not self._asinh_knees:
            raise ValueError("output_knee needs asinh_knees (a multi-knee member)")
        self._output_knee: float | None = (
            float(output_knee) if output_knee is not None else None)
        # Learned output knee: one trainable knee per band replaces the fixed
        # ``output_knee``, which is only its starting value; the model then
        # outputs electrons. Architecture-bound, so a resume/fork reads it
        # from the checkpoint (below) and only a fresh build uses the flag.
        self._learn_output_knee = bool(learn_output_knee)
        # ICNR init only shapes a FROM-SCRATCH build (below); fork/resume load
        # weights from a checkpoint, so it has no effect there.
        self._icnr = bool(icnr)
        self._seed = seed
        self._deterministic = bool(deterministic)
        # Seed BEFORE building so a from-scratch model's weight init is
        # reproducible; train() re-asserts the seed for the data pipeline.
        if seed is not None:
            seed_everything(seed, deterministic=self._deterministic)
        self._load_fn: Callable = _load_fn if _load_fn is not None else _default_load

        # Fork guard: starting from another member's weights only makes sense
        # for a NEW member — step 0, fresh optimizer, a fresh LR schedule.
        if init_weights_from is not None:
            if _checkpoint_exists(checkpoint_dir):
                raise ValueError(
                    "init_weights_from requires a virgin target dir; "
                    f"{checkpoint_dir!r} already has a checkpoint.")
            if not _checkpoint_exists(init_weights_from):
                raise ValueError(
                    f"init_weights_from: no checkpoint in {init_weights_from!r}")

        if _load_fn is not None or _checkpoint_exists(checkpoint_dir):
            self._tf_model = self._load_fn(checkpoint_dir, scale, num_res_blocks)
            # The load introspects the checkpoint's own depth (members of
            # different depths coexist in one ensemble) — reflect the actual
            # architecture, not the caller's default.
            actual = _infer_num_res_blocks(checkpoint_dir)
            if actual is not None:
                self._num_res_blocks = actual
            # A resumed member trains/infers under the knee it was created
            # with — read it from the sidecar (the passed value is ignored,
            # like depth), so continue never silently re-normalizes.
            self._asinh_knee = _infer_asinh_knee(checkpoint_dir)
            self._asinh_knees = _infer_asinh_knees(checkpoint_dir)
            self._output_knee = _infer_output_knee(checkpoint_dir)
            self._learn_output_knee = (
                _infer_learned_output_knee(checkpoint_dir) is not None)
            if self._learn_output_knee:
                self._output_knee = None
            self.id: ProvId | None = model_id_of_checkpoint(checkpoint_dir)
        elif init_weights_from is not None:
            # Fork: build the new member AS the source model — loading the
            # source checkpoint directly preserves its WHOLE architecture
            # (trunk depth, channel counts, skip structure; the loader
            # introspects all of them) and copies the weights in one step.
            # Nothing else carries over — the trainer's ckpt.step stays 0
            # and the warmup→cosine LR schedule restarts.
            self._tf_model = self._load_fn(init_weights_from, scale,
                                           num_res_blocks)
            src_blocks = _infer_num_res_blocks(init_weights_from)
            if src_blocks is not None:
                if src_blocks != num_res_blocks:
                    print(f"  note: fork source has num_res_blocks="
                          f"{src_blocks} (requested {num_res_blocks}); "
                          "the source's architecture is preserved.")
                self._num_res_blocks = src_blocks
            # A fork loads weights the source trained under its knee — inherit
            # it so the new member stays self-consistent (its inputs must be
            # normalized the way the copied weights expect). An explicitly
            # passed knee still wins (e.g. a deliberate re-normalizing fork).
            if asinh_knee is None:
                self._asinh_knee = _infer_asinh_knee(init_weights_from)
            # The knee list fixes the channel count, so a fork always takes
            # the source's.
            src_knees = _infer_asinh_knees(init_weights_from)
            if self._asinh_knees is not None and self._asinh_knees != src_knees:
                raise ValueError(f"fork source trained on knees {src_knees}; "
                                 f"cannot fork it as {self._asinh_knees}")
            self._asinh_knees = src_knees
            self._output_knee = _infer_output_knee(init_weights_from)
            self._learn_output_knee = (
                _infer_learned_output_knee(init_weights_from) is not None)
            if self._learn_output_knee:
                self._output_knee = None
            self.id = None
            print(f"  ✓ fork: architecture + weights from {init_weights_from}")
        else:
            # Fresh build (no checkpoint to introspect): match the current
            # multi-band pipeline (VIS+NISP → VIS+NISP). The wdsr default is
            # 1-channel (legacy VIS-only); without this a from-scratch model —
            # e.g. each fresh ensemble member_NN/ dir — builds a 1-channel net
            # and dies on 4-band data ("expected shape (…, 1), found (…, 4)").
            # Resumed checkpoints introspect their own nchan in load_model_from_
            # checkpoint, so they are unaffected.
            if self._learn_output_knee and (not self._asinh_knees
                                            or self._output_knee is None):
                raise ValueError("learn_output_knee needs asinh_knees and "
                                 "output_knee (its starting value)")
            n_knees = len(self._asinh_knees) if self._asinh_knees else 1
            single = self._output_knee is not None
            self._tf_model = _wdsr_build(
                scale=scale, num_res_blocks=num_res_blocks,
                nchan_in=Config.NUM_LR_CHANNELS * n_knees,
                nchan_out=Config.NUM_HR_CHANNELS * (1 if single else n_knees),
                input_knees=n_knees if single else 1,
                icnr=self._icnr,
                learned_output_knee=(self._output_knee
                                     if self._learn_output_knee else None))
            if self._learn_output_knee:
                self._output_knee = None     # the knee is learned now
            self.id = None

        self._reconstruct_fn: Callable = (
            _reconstruct_fn if _reconstruct_fn is not None else _default_reconstruct
        )

    # -- training interface --

    def _build_training_pipeline(
        self,
        dirty_path: str,
        clean_path: str,
        batch_size: int,
        *,
        augment: bool = True,
        noise_aug_rn: float = 0.0,
        bootstrap_keep: float | None = None,
        bootstrap_seed: int = 0,
        target_fwhm_arcsec: float = Config.TARGET_PSF_FWHM_ARCSEC,
    ):
        """TF data pipeline: TFRecord → parse → [bootstrap] → [crop + dihedral
        + noise] → asinh stretch → batch.

        The asinh stretch is applied AFTER the random crop, so the (per-band,
        elementwise) transcendental runs on the small training patch rather than
        the full field — ~28x less work for a 96px crop out of a 512px field.
        ``asinh`` is elementwise, so this is bit-identical to stretching first:
        ``asinh(crop(x)) == crop(asinh(x))``. With ``augment=False`` (validation)
        there is no crop/flip/noise, so the full field is stretched as before.

        Ensemble-diversity knobs (training only, all default-off/neutral):
        ``noise_aug_rn`` adds extra Gaussian noise to the LR patch in
        read-noise units (electrons, pre-stretch); ``bootstrap_keep`` ∈ (0, 1)
        keeps a deterministic pseudo-random subset of the training FIELDS —
        keyed by (``bootstrap_seed``, field index), so the same member always
        trains on the same subset across epochs and resumes.
        """
        n_lr = Config.NUM_LR_CHANNELS
        n_hr = Config.NUM_HR_CHANNELS

        def _parse_lr(raw):
            return parse_example(raw, n_lr)

        target_fwhm = validate_target_fwhm_arcsec(target_fwhm_arcsec)

        def _parse_hr(raw):
            return blur_target_tf(parse_example(raw, n_hr), target_fwhm)

        lr_ds = (tf.data.TFRecordDataset(dirty_path)
                 .map(_parse_lr, num_parallel_calls=AUTOTUNE))
        hr_ds = (tf.data.TFRecordDataset(clean_path)
                 .map(_parse_hr, num_parallel_calls=AUTOTUNE))
        ds = tf.data.Dataset.zip((lr_ds, hr_ds))
        if augment:
            if bootstrap_keep is not None and 0.0 < float(bootstrap_keep) < 1.0:
                keep = float(bootstrap_keep)
                seed0 = int(bootstrap_seed) & 0x7FFFFFFF

                def _keep(i, _pair):
                    u = tf.random.stateless_uniform(
                        [], seed=tf.stack([tf.constant(seed0, tf.int32),
                                           tf.cast(i, tf.int32)]))
                    return u < keep

                ds = (ds.enumerate()
                        .filter(cast(Callable[..., tf.Tensor], _keep))
                        .map(lambda _i, pair: pair))
            scale = self._scale
            hr_crop = Config.DEFAULT_HR_CROP_SIZE
            noise_rn = float(noise_aug_rn)

            knee = self._asinh_knee    # per-member stretch (None → per-band 100 e⁻)
            knees = self._asinh_knees

            def _crop_then_stretch(lr, hr):
                lr, hr = _augment_multiband(lr, hr, hr_crop, scale)
                lr, hr = random_dihedral(lr, hr)
                lr = add_lr_noise(lr, noise_rn)
                return stretch_pair(lr, hr, knee=knee, knees=knees)

            ds = (ds.shuffle(200)
                    .map(_crop_then_stretch, num_parallel_calls=AUTOTUNE)
                    .repeat())
        else:
            # Validation MUST stretch with the SAME member knee, or the model
            # (trained on knee-normalized inputs) would be validated on a
            # different normalization and save-best would track garbage.
            knee = self._asinh_knee
            knees = self._asinh_knees
            ds = ds.map(lambda lr, hr: stretch_pair(lr, hr, knee=knee, knees=knees),
                        num_parallel_calls=AUTOTUNE)
        return ds.batch(batch_size).prefetch(Config.TRAIN_PREFETCH_BATCHES)

    def _build_onthefly_pipeline(
        self,
        clean_path: str,
        batch_size: int,
        fwd: OnTheFlyForward,
        *,
        noise_aug_rn: float = 0.0,
        bootstrap_keep: float | None = None,
        bootstrap_seed: int = 0,
    ):
        """Training pipeline with the LIVE forward model: clean TFRecord →
        parse → [bootstrap] → full-field forward (PSF + rebin + noise +
        artifacts) → K crops → dihedral [+ LR noise] → batch, in raw
        electrons. The member's asinh stretch (:meth:`batch_stretch`) runs on
        the device inside the training step, so the CPUs never compute the
        6× wider knee stack nor copy it to the GPU.

        The dirty records are never read — every visit of a field re-draws
        the PSF (from the member's bagged pool) and the noise realization on
        the WHOLE field, then cuts ``fwd.crops_per_field`` aligned crops, so
        out-of-crop bright stars contaminate the crops exactly as they would
        a real exposure (no truncated-kernel approximation). A batch of B
        examples costs B/K field forwards. Crops of one field share one
        exposure; epochs re-realize everything.
        """
        n_lr = Config.NUM_LR_CHANNELS
        n_hr = Config.NUM_HR_CHANNELS
        c, s, k = fwd.hr_crop_size, fwd.scale, fwd.crops_per_field

        ds = (tf.data.TFRecordDataset(clean_path)
              .map(lambda raw: parse_example(raw, n_hr),
                   num_parallel_calls=AUTOTUNE))
        if bootstrap_keep is not None and 0.0 < float(bootstrap_keep) < 1.0:
            keep = float(bootstrap_keep)
            seed0 = int(bootstrap_seed) & 0x7FFFFFFF

            def _keep(i, _field):
                u = tf.random.stateless_uniform(
                    [], seed=tf.stack([tf.constant(seed0, tf.int32),
                                       tf.cast(i, tf.int32)]))
                return u < keep

            ds = (ds.enumerate()
                  .filter(cast(Callable[..., tf.Tensor], _keep))
                  .map(lambda _i, f: f))

        def _fwd(field):
            lr, hr = tf.numpy_function(
                fwd.crops, [field], [tf.float32, tf.float32])
            lr.set_shape((k, c // s, c // s, n_lr))
            hr.set_shape((k, c, c, n_hr))
            return lr, hr

        noise_rn = float(noise_aug_rn)

        def _augment(lr, hr):
            lr, hr = random_dihedral(lr, hr)
            return add_lr_noise(lr, noise_rn), hr

        # Field-level shuffle is small (each element is a full 510² field);
        # the crop-level shuffle after unbatch de-correlates the K siblings
        # of one field so a batch isn't K consecutive same-exposure crops —
        # sized to hold ≥16 fields' worth of crops whatever K is.
        return (ds.shuffle(32)
                  .map(_fwd, num_parallel_calls=AUTOTUNE)
                  .unbatch()
                  .shuffle(max(256, 4 * batch_size, 16 * k))
                  .map(_augment, num_parallel_calls=AUTOTUNE)
                  .repeat()
                  .batch(batch_size)
                  .prefetch(Config.TRAIN_PREFETCH_BATCHES))

    def batch_stretch(self) -> Callable[[tf.Tensor, tf.Tensor], tuple[tf.Tensor, tf.Tensor]]:
        """This member's ``(lr, hr)`` asinh stretch of raw electron batches:
        at every knee of a multi-knee member, else at its single knee
        (``None`` → the per-band default). The trainer applies it on the
        device to the live pipeline's batches."""
        knee = self._asinh_knee
        knees = self._asinh_knees

        def stretch(lr, hr):
            return stretch_pair(lr, hr, knee=knee, knees=knees)
        return stretch

    def _member_loss(self, loss_norm: str, knee_loss: str = "plain",
                     loss_knees: Sequence[float] | None = None,
                     loss_floor: float | None = None, knee_tilt: float = 0.0,
                     lupton: bool = False, loss_knee_weights: Sequence[float] | None = None):
        """The reconstruction loss this member trains under. A multi-knee
        member's ``knee_loss``: ``plain`` = the loss over all channels at
        once; ``balanced`` = every channel (band x knee) weighted equally. A
        single-image member's one output is re-stretched at every knee: from
        its fixed output knee, or (learned knee) from electrons.
        ``loss_knees``: score a single-image member at these of its knees
        only (it still reads every knee); ``None`` = all of them.
        ``loss_floor``: a learned-knee member's stretch floor, as a fraction
        of each band's per-pixel sky scatter (HR-equivalent, see
        :func:`loss_floor_e`); ``None``/0 = no floor.
        ``knee_tilt``: tilt the balanced loss across the scored knees, knee
        ``k`` weighing ``(k / k_ref)**knee_tilt``
        (:func:`~euclid_polish.training.losses.knee_tilt_weights`); 0 = equal.
        ``loss_knee_weights``: one weight per scored knee of the balanced
        loss (:func:`~euclid_polish.training.losses.knee_channel_weights`;
        times the tilt's when both are set); ``None`` = equal.
        ``lupton``: instead of the knee grid, one Lupton asinh magnitude per
        band softened at its per-pixel sky scatter
        (:func:`~euclid_polish.training.losses.lupton_loss`); a learned-knee
        member only, and not with ``loss_knees``/``loss_floor``/``knee_tilt``,
        which shape the knee grid it replaces."""
        if lupton:
            if not self._learn_output_knee:
                raise ValueError("lupton loss needs a learned-output-knee member "
                                 "(one that outputs electrons)")
            if loss_knees or loss_floor or knee_tilt or loss_knee_weights:
                raise ValueError("lupton loss replaces the knee grid: no loss_knees, "
                                 "loss_floor, knee_tilt or loss_knee_weights with it")
            return lupton_loss(build_loss(loss_norm), self._asinh_knees,
                               loss_floor_e(1.0, self._scale), Config.NUM_HR_CHANNELS)
        if knee_loss not in KNEE_LOSS_MODES:
            raise ValueError(f"knee_loss must be one of {KNEE_LOSS_MODES}, got {knee_loss!r}")
        if knee_tilt and not (self._asinh_knees and knee_loss == "balanced"):
            raise ValueError("knee_tilt needs a multi-knee member with knee_loss='balanced'")
        subset = tuple(float(q) for q in loss_knees) if loss_knees else None
        if subset is not None and subset == tuple(self._asinh_knees or ()):
            subset = None
        weights = (knee_tilt_weights(subset or self._asinh_knees, float(knee_tilt),
                                     Config.NUM_HR_CHANNELS)
                   if knee_tilt else None)
        if loss_knee_weights:
            if not (self._asinh_knees and knee_loss == "balanced"):
                raise ValueError("loss_knee_weights needs a multi-knee member with knee_loss='balanced'")
            n_scored = len(subset or self._asinh_knees)
            if len(loss_knee_weights) != n_scored:
                raise ValueError(f"loss_knee_weights needs one weight per scored knee ({n_scored}), "
                                 f"got {len(loss_knee_weights)}")
            per_knee = knee_channel_weights(loss_knee_weights, Config.NUM_HR_CHANNELS)
            weights = per_knee if weights is None else [a * b for a, b in zip(weights, per_knee, strict=True)]
        loss = (channel_balanced_loss(loss_norm, weights)
                if self._asinh_knees and knee_loss == "balanced"
                else build_loss(loss_norm))
        if subset is not None and not (self._learn_output_knee
                                       or self._output_knee is not None):
            raise ValueError("loss_knees needs a single-image multi-knee member "
                             "(a fixed or learned output knee)")
        scored = subset or self._asinh_knees
        if loss_floor and not self._learn_output_knee:
            raise ValueError("loss_floor needs a learned-output-knee member "
                             "(one that outputs electrons)")
        if self._learn_output_knee and loss_floor:
            member_loss = knee_floored_loss(loss, scored, loss_floor_e(float(loss_floor), self._scale),
                                            Config.NUM_HR_CHANNELS)
        elif self._learn_output_knee:
            member_loss = knee_stretched_loss(loss, scored)
        elif self._output_knee is not None:
            member_loss = knee_expanded_loss(loss, self._output_knee, scored)
        else:
            return loss
        if subset is None:
            return member_loss
        return knee_subset_loss(member_loss, self._asinh_knees, subset,
                                Config.NUM_HR_CHANNELS)

    def train(
        self,
        lr_path: str,
        hr_path: str,
        steps: int = 300_000,
        batch_size: int = 16,
        lr_peak: float = Config.LR_PEAK,
        lr_final: float = Config.LR_FINAL,
        lr_warmup_steps: int = Config.LR_WARMUP_STEPS,
        plateau_lr_enabled: bool = Config.PLATEAU_LR_ENABLED,
        plateau_lr_factor: float = Config.PLATEAU_LR_FACTOR,
        plateau_lr_patience: int = Config.PLATEAU_LR_PATIENCE,
        plateau_lr_min_delta: float = Config.PLATEAU_LR_MIN_DELTA,
        plateau_lr_min_delta_rel: float = Config.PLATEAU_LR_MIN_DELTA_REL,
        plateau_lr_cooldown: int = Config.PLATEAU_LR_COOLDOWN,
        plateau_lr_min_lr: float = Config.PLATEAU_LR_MIN_LR,
        plateau_lr_metric: str = Config.PLATEAU_LR_METRIC,
        plateau_rollback_min_gap: float = Config.PLATEAU_ROLLBACK_MIN_GAP,
        plateau_lr_recovery: bool = Config.PLATEAU_LR_RECOVERY,
        resume_track: str = "latest",
        loss_norm: str = "l1",
        noise_aug: float = 0.0,
        bootstrap: float | None = None,
        forward_onthefly: bool = False,
        psf_subset: int | None = None,
        crops_per_field: int = DEFAULT_CROPS_PER_FIELD,
        hr_crop_size: int = DEFAULT_ONTHEFLY_HR_CROP_SIZE,
        psf_warp_prob: float = Config.TRAIN_PSF_WARP_PROB,
        psf_warp_alpha_max: float = Config.TRAIN_PSF_WARP_ALPHA_MAX,
        psf_warp_sigma: float = Config.TRAIN_PSF_WARP_SIGMA,
        saturation_mask_prob: float = Config.TRAIN_SATURATION_MASK_PROB,
        target_fwhm_arcsec: float = Config.TARGET_PSF_FWHM_ARCSEC,
        star_prior_payload: dict | None = None,
        starless: bool = False,
        knee_loss: str = "plain",
        loss_knees: Sequence[float] | None = None,
        loss_floor: float | None = None,
        knee_tilt: float = 0.0,
        lupton: bool = False,
        loss_knee_weights: Sequence[float] | None = None,
        brightness_consistency: bool = False,
        noise_texture_jitter: bool = False,
        galaxy_blur_prob: float = Config.TRAIN_GALAXY_BLUR_PROB,
        galaxy_blur_fwhm_max: float = Config.TRAIN_GALAXY_BLUR_FWHM_MAX_ARCSEC,
        galaxy_flux_scale_prob: float = Config.TRAIN_GALAXY_FLUX_SCALE_PROB,
        smooth_light_prob: float = Config.TRAIN_SMOOTH_LIGHT_PROB,
        nisp_artefacts: str = Config.TRAIN_NISP_ARTEFACTS,
        blank_pixels: str | None = Config.TRAIN_BLANK_PIXELS,
        bright_stars: str = "off",
        isotropy_penalty: float = 0.0,
        isotropy_knee: float | None = None,
        isotropy_scales: Sequence[Sequence[float]] | None = None,
        isotropy_per_batch: bool = False,
        isotropy_tolerance: float | None = None,
        real_equivariance: float = 0.0,
        real_equivariance_tiles: str | None = None,
        real_equivariance_batch: int | None = None,
        real_equivariance_ramp: tuple[float, float] | None = None,
        real_equivariance_mask: tuple[int, int] | None = None,
        jit_compile: bool = False,
        mixed_precision: bool = False,
        steps_per_call: int = Config.TRAIN_STEPS_PER_CALL,
        device_prefetch: bool = Config.TRAIN_DEVICE_PREFETCH,
        **kwargs,
    ) -> None:
        """Train the model on TFRecord files at ``lr_path`` and ``hr_path``.

        Validation paths are derived by replacing ``_train.`` with
        ``_validate.`` in the filenames. All extra ``kwargs`` are forwarded
        verbatim to :class:`~euclid_polish.training.trainer.Trainer.train`
        (e.g. ``evaluate_every``, ``step_callback``, ``eval_callback``).

        Ensemble-diversity knobs: ``loss_norm`` picks the reconstruction
        loss (``l1``/``l2``/``l3`` p-norms or ``mse``, see
        :func:`~euclid_polish.training.losses.build_loss`); ``noise_aug`` adds
        extra LR noise in read-noise units; ``bootstrap`` ∈ (0, 1) trains on
        that fraction of the fields (deterministic subset keyed by the seed).

        ``loss_norm`` also gates the plateau LR guard: it applies ONLY to
        losses with a degenerate skip-only basin (L1, see
        :func:`~euclid_polish.training.loss_names.plateau_guard_applies`).
        For L2/L3/MSE the guard is forced off regardless of
        ``plateau_lr_enabled`` — that basin isn't a low-loss optimum for them,
        so the guard never helps and misfires on their genuine slow climbs.

        ``forward_onthefly`` switches the TRAINING inputs to the live forward
        model (see :class:`~euclid_polish.training.forward_onthefly
        .OnTheFlyForward`): the dirty records are ignored; each visit of a
        clean field re-draws PSF + noise on the FULL field and cuts
        ``crops_per_field`` random crops of ``hr_crop_size`` HR pixels. The
        defaults are eight 256² crops; the crop shuffle mixes their parent
        exposures before batching. ``psf_subset`` bags the member's PSF
        pool to that many source clusters (keyed by the seed). ``psf_warp_*``
        controls polish-pub-style elastic deformation of each training
        exposure's sampled PSF; the clean/HR target is never warped.
        ``saturation_mask_prob`` controls the minority of above-well sources
        converted to dark-core MER masks; it is capped at 0.5 so intact bright
        stars remain common in the live training distribution. Sources far
        above the well are masked more often
        (``Config.SATURATION_MASK_PROB_BRIGHT``), as in real MER fields.
        Stars are injected at the activated stellar prior's density, the
        density generation uses for the validate/test stars.

        Validation always uses the record-based full set, no noise/forward
        randomness, and the L1 metric-space pipeline — members with
        different knobs stay comparable. Its target follows the member's
        regime (see :func:`member_record_paths`).

        Faster steps, both off by default: ``jit_compile`` compiles the
        gradient step with XLA; ``mixed_precision`` runs the residual
        blocks' convolutions in bfloat16. Either trains a rebuilt copy of the
        network (:meth:`_training_network`) whose checkpoints load into the
        standard float32 build, which inference keeps using.
        ``steps_per_call`` and ``device_prefetch`` feed the GPU faster (see
        :class:`~euclid_polish.training.trainer.Trainer`); the steps are the
        same.

        ``isotropy_penalty`` λ > 0 adds λ × the residual-isotropy penalty
        (:mod:`~euclid_polish.training.isotropy`) to the objective: on
        average over recent batches, the error stretched at
        ``isotropy_knee`` (e⁻, default 0.01) must not prefer a direction,
        which the pixel-axis grid does, at the ``isotropy_scales``
        ((window px, shortest period px, longest period px[, weight]) each;
        ``None`` → ``training.isotropy.DEFAULT_SCALES``). ``isotropy_per_batch``
        judges each batch's directions by that batch alone (moving-average
        decay 0). ``isotropy_tolerance`` is the dead zone of the excess
        (``None`` → ``training.isotropy.DEFAULT_TOLERANCE``, 0.05). It
        needs a learned output knee (electrons out) and live
        training (electrons in).

        ``real_equivariance`` λ > 0 adds λ × the real-sky dihedral
        equivariance penalty (:mod:`~euclid_polish.training.equivariance`):
        on random crops of the real Euclid LR tiles in
        ``real_equivariance_tiles`` (``(N, S, S, 4)`` float32 electrons,
        ``.npy``), the SR of a flipped/rotated crop must be the flipped/rotated
        SR, scored as a plain MSE of the stretched output before the knee
        head. ``real_equivariance_batch`` real crops per step (``None`` →
        ``batch_size``), each the training crop's LR size.
        ``real_equivariance_ramp`` (start, full) fractions of ``steps`` over
        which λ ramps in from 0 (``None`` →
        ``training.equivariance.DEFAULT_RAMP``, 20%→40%).
        ``real_equivariance_mask`` (border, blank margin) in LR px: the crop
        edge and the neighbourhood of exactly-zero input pixels are not
        charged (``None`` → ``training.equivariance.DEFAULT_MASK``; (0, 0) =
        unmasked, the members before 11-25). Needs a learned-output-knee
        member on the live forward.
        """
        # Re-assert the seed before the data pipeline is defined so its shuffle
        # / augmentation draws are reproducible (the model was already seeded +
        # built in __init__).
        if self._seed is not None:
            seed_everything(self._seed, deterministic=self._deterministic)
        target_fwhm = validate_target_fwhm_arcsec(target_fwhm_arcsec)
        if not float(isotropy_penalty) >= 0.0:
            raise ValueError(f"isotropy_penalty must be non-negative, got {isotropy_penalty!r}")
        if isotropy_penalty and not (self._learn_output_knee and forward_onthefly):
            raise ValueError("isotropy_penalty needs a learned-output-knee member (electrons "
                             "out) trained on the live (on-the-fly) forward model (electrons in)")
        if brightness_consistency and not (self._learn_output_knee and forward_onthefly):
            raise ValueError("brightness_consistency needs a learned-output-knee member "
                             "(electrons out) trained on the live (on-the-fly) forward "
                             "model (electrons in)")
        if not float(real_equivariance) >= 0.0:
            raise ValueError(f"real_equivariance must be non-negative, got {real_equivariance!r}")
        if real_equivariance and not (self._learn_output_knee and forward_onthefly):
            raise ValueError("real_equivariance needs a learned-output-knee member (electrons "
                             "out) trained on the live (on-the-fly) forward model (electrons in)")
        if real_equivariance and not real_equivariance_tiles:
            raise ValueError("real_equivariance needs real_equivariance_tiles (a .npy of real "
                             "LR tiles)")
        ramp = tuple(float(v) for v in (real_equivariance_ramp or EQUIVARIANCE_DEFAULT_RAMP))
        if len(ramp) != 2 or not 0.0 <= ramp[0] <= ramp[1] <= 1.0:
            raise ValueError(f"real_equivariance_ramp must be two fractions 0 <= start <= full "
                             f"<= 1, got {real_equivariance_ramp!r}")
        mask = tuple(int(v) for v in (EQUIVARIANCE_DEFAULT_MASK if real_equivariance_mask is None
                                      else real_equivariance_mask))
        if real_equivariance and (len(mask) != 2 or min(mask) < 0
                                  or 2 * mask[0] >= int(hr_crop_size) // self._scale):
            raise ValueError(f"real_equivariance_mask must be (border, blank margin) LR px, both "
                             f">= 0, the border leaving part of the {int(hr_crop_size) // self._scale}"
                             f"-px real crop, got {real_equivariance_mask!r}")
        scales = canonical_scales(isotropy_scales or DEFAULT_ISOTROPY_SCALES)
        if isotropy_penalty and max(scale[0] for scale in scales) > int(hr_crop_size):
            raise ValueError(f"isotropy windows {[int(s[0]) for s in scales]} must fit the "
                             f"{int(hr_crop_size)}-px training crops")
        train_hr_path, valid_lr_path, valid_hr_path = member_record_paths(
            lr_path, hr_path,
            starless=bool(starless), forward_onthefly=bool(forward_onthefly),
        )
        brightness = None
        if forward_onthefly:
            psf_sets, note = member_psf_sets(seed=self._seed,
                                             psf_subset=psf_subset)
            if brightness_consistency:
                bands = [Config.get_band(name) for name in Config.HR_TARGET_BAND_NAMES]
                brightness = BrightnessConsistency(
                    [core_kernel(psf_sets[band.name].mean().data, BRIGHTNESS_KERNEL_PX)
                     for band in bands],
                    [band.mer_rms_e for band in bands],
                    [block_noise_factors(band, BRIGHTNESS_SCALES) for band in bands],
                    scales=BRIGHTNESS_SCALES, rebin=self._scale)
            print(f"  on-the-fly forward: {note} · "
                  f"{int(crops_per_field)} × {int(hr_crop_size)}px HR "
                  "crops/field · "
                  f"PSF warp p={float(psf_warp_prob):g}, "
                  f"alpha<= {float(psf_warp_alpha_max):g}, "
                  f"sigma={float(psf_warp_sigma):g}px · "
                  f"dark-core p={float(saturation_mask_prob):g}")
            # Stars are injected fresh each visit in BOTH regimes; ``starless``
            # only picks the target — the starless scene (erase) vs the
            # with-stars scene (reconstruct).
            fwd = OnTheFlyForward(psf_sets, seed=self._seed,
                                  crops_per_field=int(crops_per_field),
                                  hr_crop_size=int(hr_crop_size),
                                  scale=self._scale,
                                  starless=bool(starless),
                                  psf_warp_prob=float(psf_warp_prob),
                                  psf_warp_alpha_max=float(psf_warp_alpha_max),
                                  psf_warp_sigma=float(psf_warp_sigma),
                                  saturation_mask_prob=float(
                                      saturation_mask_prob),
                                  target_fwhm_arcsec=target_fwhm,
                                  star_prior_payload=star_prior_payload,
                                  noise_texture_jitter=bool(noise_texture_jitter),
                                  galaxy_blur_prob=float(galaxy_blur_prob),
                                  galaxy_blur_fwhm_max_arcsec=float(galaxy_blur_fwhm_max),
                                  galaxy_flux_scale_prob=float(galaxy_flux_scale_prob),
                                  smooth_light_prob=float(smooth_light_prob),
                                  nisp_artefacts_mode=str(nisp_artefacts or "off"),
                                  blank_pixels=blank_pixels or None,
                                  **bright_star_kwargs(bright_stars))
            if (bright_stars or "off") != "off":
                print(f"  bright stars: {bright_stars} (sky/observation/bright_stars.py)")
            print("  blank pixels: " + (
                f"pixels no exposure measured and bright star cores, {fwd.blank_pixels.upper()} rates"
                if fwd.blank_pixels else "off (legacy rectangular saturation blackout)"))
            if fwd.galaxy_blur_prob:
                print(f"  galaxy pre-blur: p={fwd.galaxy_blur_prob:g}, FWHM ~ U(0, "
                      f"{fwd.galaxy_blur_fwhm_max_arcsec:g})\" (stars stay sharp)")
            if fwd.galaxy_flux_scale_prob:
                lo, hi = Config.TRAIN_GALAXY_FLUX_SCALE_RANGE
                print(f"  galaxy flux scale: p={fwd.galaxy_flux_scale_prob:g}, s ~ LogU({lo:g}, "
                      f"{hi:g}) (stars untouched)")
            if fwd.smooth_light_prob:
                lo, hi = Config.TRAIN_SMOOTH_LIGHT_RE_ARCSEC
                print(f"  smooth light: p={fwd.smooth_light_prob:g}, Sersic r_e ~ LogU({lo:g}, {hi:g})\" "
                      "in truth and input (training/smooth_light.py)")
            if fwd.nisp_artefacts != "off":
                print(f"  NISP artefacts: {fwd.nisp_artefacts} "
                      + ("(real DR1 single-band stamps pasted into the input, then " if fwd.nisp_artefacts == "real"
                         else "(")
                      + "the viewer's single-band mask; sky/observation/nisp_artefacts.py)")
            if fwd.noise_texture_jitter:
                lo, hi = Config.NOISE_TEXTURE_JITTER_EXPOSURES
                print(f"  noise texture: randomised ({lo}-{hi} dithered exposures, "
                      f"white share up to {Config.NOISE_TEXTURE_JITTER_WHITE_MAX:g})")
            if fwd.inject_stars:
                print(f"  on-the-fly stars: {fwd.star_density_arcmin2:.3f} "
                      "per arcmin²")
            train_ds = self._build_onthefly_pipeline(
                hr_path, batch_size, fwd,
                noise_aug_rn=float(noise_aug),
                bootstrap_keep=bootstrap,
                bootstrap_seed=(self._seed if self._seed is not None else 0))
        else:
            train_ds = self._build_training_pipeline(
                lr_path, train_hr_path, batch_size,
                noise_aug_rn=float(noise_aug),
                bootstrap_keep=bootstrap,
                bootstrap_seed=(self._seed if self._seed is not None else 0),
                target_fwhm_arcsec=target_fwhm)

        equivariance = None
        equivariance_ramp = (0, 0)
        equivariance_fields: dict[str, object] = {}
        if real_equivariance:
            tiles = load_real_tiles(str(real_equivariance_tiles))
            real_batch = int(real_equivariance_batch or batch_size)
            real_crop = int(hr_crop_size) // self._scale
            real_ds = real_crop_dataset(
                tiles, crop=real_crop, batch_size=real_batch,
                seed=(self._seed if self._seed is not None else 0) + 0x5EA1)
            train_ds = tf.data.Dataset.zip((train_ds, real_ds)).map(
                lambda pair, real: (pair[0], pair[1], real)).prefetch(2)
            knee, knees = self._asinh_knee, self._asinh_knees
            equivariance = RealEquivariance(
                lambda lr: stretch_pair(lr, lr, knee=knee, knees=knees)[0],
                source=_os.path.basename(str(real_equivariance_tiles)),
                border=mask[0], blank_margin=mask[1])
            equivariance_ramp = (round(ramp[0] * int(steps)), round(ramp[1] * int(steps)))
            equivariance_fields = {
                "real_equivariance": float(real_equivariance),
                "real_equivariance_tiles": str(real_equivariance_tiles),
                "real_equivariance_n_tiles": int(tiles.shape[0]),
                "real_equivariance_batch": real_batch,
                "real_equivariance_ramp": list(ramp),
                "real_equivariance_form": EQUIVARIANCE_FORM,
                "real_equivariance_mask": list(mask),
            }
            print(f"  real-sky equivariance: λ={float(real_equivariance):g}, {real_batch} × "
                  f"{real_crop}² LR crops/step from {int(tiles.shape[0])} tiles "
                  f"({real_equivariance_tiles}), ramped in over {ramp[0] * 100:g}–{ramp[1] * 100:g}% "
                  f"of the run (steps {equivariance_ramp[0]}→{equivariance_ramp[1]})"
                  + (f", masked: {mask[0]} LR px border, {mask[1]} LR px around blank input pixels"
                     if any(mask) else ", unmasked"))

        valid_ds = self._build_training_pipeline(
            valid_lr_path, valid_hr_path, batch_size, augment=False,
            target_fwhm_arcsec=target_fwhm,
        )

        # Warmup → cosine LR, scaled to THIS run's `steps`. The old flat 5e-4
        # head (piecewise, step-downs at 50%/80%) was too hot to settle, so
        # PSNR climbed then drifted back to the degenerate skip-only floor and
        # sat there until the fixed 50%-of-steps step-down — the long ~43.5 dB
        # plateau. Decaying smoothly from the start removes that flat region.
        # The warmup also tames the early gradient spikes on the regenerated
        # (saturation-masked) data. The spike guard and (when enabled; off by
        # default since 2026-09-25) the plateau guard apply on top of this
        # schedule.
        lr_schedule = WarmupCosineDecay(
            peak_lr=lr_peak, final_lr=lr_final,
            warmup_steps=lr_warmup_steps, total_steps=steps,
        )
        # The plateau guard (reduce-LR + degenerate-basin rollback) exists only
        # to escape L1's skip-only basin. For the large-residual losses that
        # basin isn't a low-loss optimum, so the guard never helps and its
        # stall detector misfires on their genuine slow climbs — disable it.
        if plateau_lr_enabled and not plateau_guard_applies(loss_norm):
            print(f"  plateau LR guard OFF for loss={loss_norm} "
                  f"(no degenerate basin off L1 — guard is L1-only)")
            plateau_lr_enabled = False
        provenance_fields: dict[str, object] = {
            "forward_onthefly": bool(forward_onthefly),
            **equivariance_fields,
        }
        if forward_onthefly:
            # Live training draws noise from the code's noise model; record it
            # the same way generated records do.
            provenance_fields["noise_model"] = Config.NOISE_MODEL
        if galaxy_flux_scale_prob and not forward_onthefly:
            raise ValueError("galaxy_flux_scale_prob needs the live (on-the-fly) forward model")
        if smooth_light_prob and not forward_onthefly:
            raise ValueError("smooth_light_prob needs the live (on-the-fly) forward model")
        if (nisp_artefacts or "off") != "off" and not forward_onthefly:
            raise ValueError("nisp_artefacts needs the live (on-the-fly) forward model")
        if galaxy_blur_prob and not forward_onthefly:
            raise ValueError("galaxy_blur_prob needs the live (on-the-fly) "
                             "forward model; record truths are fixed")
        if noise_texture_jitter and not forward_onthefly:
            raise ValueError("noise_texture_jitter needs the live (on-the-fly) "
                             "forward model; record noise is fixed")
        isotropy = None
        if isotropy_penalty:
            knee = float(isotropy_knee) if isotropy_knee else DEFAULT_ISOTROPY_KNEE_E
            tolerance = (DEFAULT_ISOTROPY_TOLERANCE if isotropy_tolerance is None
                         else float(isotropy_tolerance))
            isotropy = MultiScaleIsotropy(scales, knee_e=knee, n_bands=Config.NUM_HR_CHANNELS,
                                          tolerance=tolerance,
                                          **({"decay": 0.0} if isotropy_per_batch else {}))
            provenance_fields["isotropy_penalty"] = float(isotropy_penalty)
            provenance_fields["isotropy_knee"] = knee
            provenance_fields["isotropy_scales"] = [list(scale) for scale in scales]
            provenance_fields["isotropy_tolerance"] = tolerance
            if isotropy_per_batch:
                provenance_fields["isotropy_per_batch"] = True
        loss = self._member_loss(loss_norm, knee_loss, loss_knees, loss_floor, knee_tilt,
                                 lupton=bool(lupton), loss_knee_weights=loss_knee_weights)
        if loss_knee_weights:
            provenance_fields["loss_knee_weights"] = [float(w) for w in loss_knee_weights]
            scored = tuple(loss_knees) if loss_knees else self._asinh_knees
            print("  loss knee weights: " + ", ".join(
                f"{q:g} e⁻ {float(w):g}" for q, w in zip(scored, loss_knee_weights, strict=True)))
        if lupton:
            provenance_fields["lupton_loss"] = True
            print("  Lupton loss: asinh(x / s) per band, s (e⁻/HR px) = " + ", ".join(
                f"{b} {f:.3g}" for b, f in zip(Config.LR_INPUT_BAND_NAMES,
                                              loss_floor_e(1.0, self._scale), strict=True)))
        if brightness is not None:
            provenance_fields["brightness_consistency"] = True
            print(f"  brightness consistency: {brightness.describe()}")
        if knee_tilt:
            provenance_fields["knee_tilt"] = float(knee_tilt)
            scored = tuple(loss_knees) if loss_knees else self._asinh_knees
            weights = knee_tilt_weights(scored, float(knee_tilt), 1)
            print(f"  knee tilt {float(knee_tilt):+g}: weights " + ", ".join(
                f"{q:g} e⁻ {w:.2f}" for q, w in zip(scored, weights, strict=True)))
        if loss_floor:
            print("  loss floor (e⁻/HR px): " + ", ".join(
                f"{b} {f:.3g}" for b, f in zip(Config.LR_INPUT_BAND_NAMES,
                                              loss_floor_e(float(loss_floor), self._scale), strict=True)))
        if loss_knees:
            print("  loss knees (e⁻): " + ",".join(f"{q:g}" for q in loss_knees)
                  + " of the input knees " + ",".join(f"{q:g}" for q in self._asinh_knees))
        net = (self._training_network(mixed_precision=bool(mixed_precision))
               if jit_compile or mixed_precision else self._tf_model)
        if jit_compile or mixed_precision:
            print("  training step: "
                  + " + ".join(name for name, on in (("XLA", jit_compile),
                                                     ("bf16 blocks", mixed_precision)) if on))
        trainer = Trainer(net, learning_rate=lr_schedule,
                          checkpoint_dir=self._checkpoint_dir,
                          loss=loss, knees=self._asinh_knees,
                          output_knee=self._output_knee,
                          output_electrons=self._learn_output_knee,
                          seed=self._seed, deterministic=self._deterministic,
                          plateau_lr_enabled=plateau_lr_enabled,
                          plateau_lr_factor=plateau_lr_factor,
                          plateau_lr_patience=plateau_lr_patience,
                          plateau_lr_min_delta=plateau_lr_min_delta,
                          plateau_lr_min_delta_rel=plateau_lr_min_delta_rel,
                          plateau_lr_cooldown=plateau_lr_cooldown,
                          plateau_lr_min_lr=plateau_lr_min_lr,
                          plateau_lr_metric=plateau_lr_metric,
                          plateau_rollback_min_gap=plateau_rollback_min_gap,
                          plateau_lr_recovery=plateau_lr_recovery,
                          resume_track=resume_track,
                          provenance_fields=provenance_fields,
                          jit_compile=bool(jit_compile),
                          steps_per_call=int(steps_per_call),
                          device_prefetch=bool(device_prefetch),
                          # The live pipeline yields raw electrons; the record
                          # pipeline stretches on the CPU as before.
                          batch_stretch=(self.batch_stretch() if forward_onthefly
                                         else None),
                          isotropy=isotropy,
                          isotropy_weight=float(isotropy_penalty),
                          brightness=brightness,
                          equivariance=equivariance,
                          equivariance_weight=float(real_equivariance),
                          equivariance_ramp=equivariance_ramp)
        trainer.train(train_ds, valid_ds, steps=steps, **kwargs)

        if _checkpoint_exists(self._checkpoint_dir):
            self._tf_model = self._load_fn(
                self._checkpoint_dir, self._scale, self._num_res_blocks
            )
            self.id = model_id_of_checkpoint(self._checkpoint_dir)

    def _training_network(self, *, mixed_precision: bool):
        """This model's network rebuilt for faster training steps, holding
        its current weights: weight norms initialised at build (no per-call
        check, which XLA needs) and, with ``mixed_precision``, bfloat16
        residual blocks. The variables are the same, so its checkpoints load
        into the standard build."""
        src = self._tf_model
        initialize_weight_norms(src)     # a fresh model's first call would
        nchan_in, nchan_out = int(src.input_shape[-1]), int(src.output_shape[-1])
        # A single-image multi-knee member reads K knee blocks of its bands
        # (the loader's rule, see load_model_from_checkpoint).
        input_knees = (nchan_in // nchan_out
                       if 1 < nchan_out < nchan_in and nchan_in % nchan_out == 0 else 1)
        # A learned head keeps its own bounds (set_weights copies its knees).
        bounds = learned_knee_bounds(src)
        net = _wdsr_build(
            scale=self._scale, num_res_blocks=self._num_res_blocks,
            nchan_in=nchan_in, nchan_out=nchan_out, input_knees=input_knees,
            **({} if bounds is None else
               {"learned_output_knee": middle_knee(*bounds), "learned_knee_bounds": bounds}),
            mixed_precision=mixed_precision, eager_weight_norm_init=True)
        net.set_weights(src.get_weights())
        return net

    # -- inference interface --

    def _knee_kw(self) -> dict:
        """``{"knee": …}`` for the reconstruct call when this member trained
        under a non-default asinh knee (``{"knees": …}`` for a multi-knee
        member), else ``{}`` — so the default-100 e⁻ path is byte-for-byte
        the old call and test-injected reconstruct doubles (which take no
        ``knee``) keep working."""
        knees = getattr(self, "_asinh_knees", None)
        if knees and getattr(self, "_learn_output_knee", False):
            return {"knees": knees, "output_electrons": True}
        output_knee = getattr(self, "_output_knee", None)
        if knees and output_knee is not None:
            return {"knees": knees, "output_knee": output_knee}
        if knees:
            return {"knees": knees}
        knee = getattr(self, "_asinh_knee", None)
        return {} if knee is None else {"knee": knee}

    def upsample_heads(self, arr: np.ndarray) -> np.ndarray:
        """Every knee's SR image of a multi-knee member: ``(K, H·scale,
        W·scale, C)`` electrons in knee order (``upsample_array`` returns one
        of them)."""
        if (not getattr(self, "_asinh_knees", None)
                or getattr(self, "_output_knee", None) is not None
                or getattr(self, "_learn_output_knee", False)):
            raise ValueError("upsample_heads needs a multi-knee member with one image per knee")
        return reconstruct_heads(self._tf_model, arr, knees=self._asinh_knees)

    def upsample_array(self, arr: np.ndarray) -> np.ndarray:
        """Super-resolve a bare numpy array (raw electrons); return the SR array.

        Input is 2D ``(H, W)`` or 3D ``(H, W, C)``. Output is
        ``(H·scale, W·scale)`` (single-output) or ``(H·scale, W·scale, C)``
        (4-band model).
        """
        _lr_display, sr_data = self._reconstruct_fn(
            self._tf_model, arr, **self._knee_kw())
        return np.asarray(sr_data, dtype=np.float32)

    def upsample(self, lr: Image, *, store=None) -> Image:
        """Super-resolve an LR :class:`Image` into an SR Image (role ``'sr'``).

            sr = model.upsample(lr)

        The SR image's stamp parents are ``(self.id, lr's id)`` (``self.id`` is
        omitted when ``None`` — a legacy checkpoint with no provenance sidecar;
        ``lr``'s id comes from its embedded stamp when present). The new id is
        minted via ``store`` (or ``default_store()``), guarded so a store
        failure degrades to an unstamped-but-correct artifact.
        """
        _lr_display, sr_data = self._reconstruct_fn(
            self._tf_model, lr.data, **self._knee_kw())
        sr_data = np.asarray(sr_data, dtype=np.float32)
        bands = lr.band_names if sr_data.ndim == 3 and sr_data.shape[-1] == len(lr.band_names) else ("VIS",)
        lr_id = lr.stamp.id if lr.stamp is not None else None
        parents = tuple(p for p in (self.id, lr_id) if p is not None)
        return Image(
            data=sr_data, pixel_scale_arcsec=_HR_SCALE, band_names=bands,
            is_clean=True, role=Role.SR, subset=lr.subset,
            stamp=Stamp(id=mint_id(store), parents=parents, schema_version=3,
                        subset=lr.subset))

    def upsample_batch(
        self,
        lr_images: ImageSet,
        *,
        on_progress: Callable | None = None,
        log: Callable | None = None,
    ) -> ImageSet:
        """Super-resolve each image in ``lr_images``; return an eager :class:`ImageSet`.

        Streams ``lr_images`` lazily — if it is backed by a TFRecord, only one
        image is held in memory at a time. The returned set is eager (all SR
        results materialised in a list).
        """
        emit = log or (lambda m: None)
        sr_list = []
        for i, lr in enumerate(lr_images):
            sr = self.upsample(lr)
            sr_list.append(sr)
            emit(f"SR idx {i} → {sr.data.shape}")
            if on_progress:
                on_progress(i + 1, None, f"idx {i}")
        return ImageSet.from_images(sr_list)

    # NOTE: the eval interface lives on the runners (run_catalog_eval /
    # run_grouped_analysis) and loads the ENSEMBLE — Model is the internal
    # per-member implementation and is never evaluated directly anymore.
