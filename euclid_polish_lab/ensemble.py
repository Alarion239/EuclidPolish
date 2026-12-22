"""Networks of the registry: load some of them by name, run them, train new ones.

Each network is a checkpoint of :class:`~euclid_polish.model.Model` in ``<base_dir>/member_NNN/``. The
registry (:mod:`euclid_polish_lab.ensemble_registry`) says which folders count.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from euclid_polish.image import ImageSet
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.instrument import EUCLID, PSNR_PEAK_STRETCHED
from euclid_polish.model import Model
from euclid_polish.training.checkpoints import last_state_step
from euclid_polish.training.forward_onthefly import live_kernels
from euclid_polish.training.kinds import check_retired
from euclid_polish.training.models.output_knee import learned_knee_bounds
from euclid_polish.training.origin import checkpoint_exists
from euclid_polish.training.recipe import (
    LEARNED_KNEE_BOUNDS_E,
    ExecutionSettings,
    TrainingRecipe,
)
from euclid_polish.training.settings import NetworkSettings, SceneSettings, ScheduleSettings
from euclid_polish.training.target_blur import (
    blur_target_array,
    validate_target_fwhm_arcsec,
)
from euclid_polish_lab import ensemble_registry

# The console and analysis scripts import these three functions from here.
from euclid_polish_lab.ensemble_registry import default_ensemble_dir as default_ensemble_dir
from euclid_polish_lab.ensemble_registry import member_fingerprint as member_fingerprint
from euclid_polish_lab.ensemble_registry import member_fingerprints as member_fingerprints
from euclid_polish_lab.eval.subsets import eval_subset
from euclid_polish_lab.training.members import MemberTrainSpec, continued_run_settings


class TrainingDiverged(RuntimeError):
    """Members whose training stopped before its last step because the loss kept exploding.

    Parameters
    ----------
    stopped : dict of str to (int, int)
        Member name to the step it stopped at and the step it was meant to reach.

    Attributes
    ----------
    stopped : dict of str to (int, int)
    """

    def __init__(self, stopped: dict[str, tuple[int, int]]) -> None:
        self.stopped = stopped
        super().__init__("training diverged: " + ", ".join(
            f"{name} stopped at step {step:,} of {target:,}" for name, (step, target) in stopped.items()))


def _psnr(a: np.ndarray, b: np.ndarray, peak: float) -> float:
    """PSNR in dB over the common region, computed in float32 as the training metric is.

    :func:`euclid_polish.image.metrics.psnr` computes in float64 and differs in the last digits.
    """
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    a, b = np.asarray(a)[:h, :w], np.asarray(b)[:h, :w]
    mse = float(np.mean((a - b) ** 2))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * np.log10(peak * peak / mse))


def _folders_of(labels: Sequence[str], folders: Sequence[str], *, include_universal: bool) -> list[str]:
    """The folders of the networks ``labels``, in that order, out of ``folders``.

    Raises
    ------
    ValueError
        If a label is not among them or is listed twice.
    """
    by_name = {os.path.basename(folder): folder for folder in folders}
    names = [ensemble_registry.member_name(label) for label in labels]
    for i, name in enumerate(names):
        if name in names[:i]:
            raise ValueError(f"{name} is listed twice")
        if name not in by_name:
            kind = "an active or a universal model" if include_universal else "an active model"
            raise ValueError(f"{name} is not {kind} with a checkpoint")
    return [by_name[name] for name in names]


class EnsembleModel:
    """Networks of the registry, loaded together and run one by one.

    Parameters
    ----------
    base_dir : str
        Folder with the ``member_NNN`` folders.
    labels : sequence of str, optional
        The networks to load, in this order, as ``"279"``, ``"279·psnr"`` or ``"member_279"``. Default:
        every active member.
    include_universal : bool
        Accept the universal models of the registry as ``labels``, which must then be given.
    starless : bool
        Only False: every network keeps the stars.
    num_res_blocks : int
        Depth for a checkpoint that does not tell its own.

    Raises
    ------
    ValueError
        If a label names no such network, or a network is neither POLISH nor EuclidPOLISH.
    """

    def __init__(self, base_dir: str, *, labels: Sequence[str] | None = None,
                 include_universal: bool = False, starless: bool = False,
                 num_res_blocks: int = NetworkSettings.num_res_blocks) -> None:
        check_retired("starless", starless)
        if include_universal and labels is None:
            raise ValueError("include_universal needs explicit labels")
        self.base_dir = base_dir
        folders = [folder for folder in ensemble_registry.active_member_dirs(base_dir)
                   if checkpoint_exists(folder)]
        if include_universal:
            folders += ensemble_registry.universal_member_dirs(base_dir)
        if labels is not None:
            folders = _folders_of(labels, folders, include_universal=include_universal)
        self._models = [Model(folder, num_res_blocks=int(num_res_blocks)) for folder in folders]
        self._labels = [f"{os.path.basename(folder).removeprefix('member_')}·psnr" for folder in folders]

    @property
    def members(self) -> list[Model]:
        """The networks."""
        return list(self._models)

    @property
    def member_labels(self) -> list[str]:
        """The label of each network, such as ``"279·psnr"``."""
        return list(self._labels)

    def member_arrays(self, lr_array: np.ndarray, indices: Sequence[int] | None = None) -> np.ndarray:
        """Run the networks on one LR cube.

        Like :meth:`Model.upsample_array <euclid_polish.model.Model.upsample_array>`, this applies neither
        the artifact mask of a network nor the rule for NaN pixels, which
        :class:`~euclid_polish.inference.SuperResolver` does.

        Parameters
        ----------
        lr_array : array
            LR cube ``(H, W, bands)`` in electrons.
        indices : sequence of int, optional
            Positions of the networks to run, in this order. Default: all.

        Returns
        -------
        array
            The SR cubes ``(networks, 2H, 2W, bands)`` in electrons.
        """
        if not self._models:
            raise RuntimeError(f"no model is loaded from {self.base_dir!r}")
        models = self._models if indices is None else [self._models[int(i)] for i in indices]
        return np.stack([model.upsample_array(lr_array) for model in models], axis=0)


def train_members(
    base_dir: str,
    lr_path: str,
    hr_path: str,
    specs: Sequence[MemberTrainSpec],
    *,
    scale: int = EUCLID.rebin,
    num_res_blocks: int = NetworkSettings.num_res_blocks,
    batch_size: int = ScheduleSettings.batch_size,
    on_member: Callable[[int, int, Model], None] | None = None,
    on_diverged: Callable[[int, int, int], None] | None = None,
    **train_kwargs: Any,
) -> list[Model]:
    """Train a list of networks in ``base_dir``, one after the other.

    Every new network gets an ``origin.json`` with its settings.

    Parameters
    ----------
    base_dir : str
        Folder with the ``member_NNN`` folders.
    lr_path, hr_path : str
        Record files of the dirty and the clean training scenes.
    specs : sequence of MemberTrainSpec
        The jobs.
    scale, num_res_blocks : int
        Architecture of new networks whose job does not say. A checkpoint on disk keeps its own depth.
    batch_size : int
        Crops per step.
    on_member : callable, optional
        Called as ``on_member(i, n, model)`` when job ``i`` of ``n``, from 1, has finished.
    on_diverged : callable, optional
        Called as ``on_diverged(i, n, step)`` instead when the job gave up at ``step``.
    **train_kwargs
        Settings for all jobs, such as ``evaluate_every`` and ``lr_peak``, and further arguments of
        :meth:`Model.train <euclid_polish.model.Model.train>`, such as callbacks. A new member takes the
        default of a setting of the whole run that is not given; a continued one takes that of its own run
        (:func:`~euclid_polish_lab.training.members.continued_run_settings`).

    Returns
    -------
    list of Model
        The trained networks.

    Raises
    ------
    ValueError
        If ``specs`` is empty, or if the settings of a job do not fit its network.
    TrainingDiverged
        After all jobs, if any of them gave up.
    """
    if not specs:
        raise ValueError("no member specs to train")
    run = {name: train_kwargs.pop(name) for name in TrainingRecipe.SETTINGS if name in train_kwargs}
    run["batch_size"] = batch_size
    trained: list[Model] = []
    stopped: dict[str, tuple[int, int]] = {}
    for i, spec in enumerate(specs, start=1):
        folder = os.path.join(base_dir, spec.name)
        settings = continued_run_settings(folder, run) if spec.op == "continue" else run
        model, recipe = _open_member(folder, spec, settings, scale=scale, num_res_blocks=num_res_blocks)
        # A fork keeps the bounds of its source's output knee.
        bounds = learned_knee_bounds(getattr(model, "_tf_model", None)) or LEARNED_KNEE_BOUNDS_E
        origin = None if spec.op == "continue" else recipe.to_origin(
            op=spec.op, forked_from=spec.forked_from, learned_knee_bounds=bounds) | live_kernels(spec)
        # A continued member goes on from its last validation. An older folder does not have that: there the
        # best checkpoint is taken, because the newest one may come from a stretch without progress.
        no_last = spec.op == "continue" and last_state_step(folder) is None
        step = model.train(lr_path, hr_path, resume_track="psnr" if no_last else "latest",
                           origin=origin, **recipe.train_kwargs(), **train_kwargs)
        if step is not None:
            stopped[spec.name] = (step, int(spec.target_steps))
            if on_diverged is not None:
                on_diverged(i, len(specs), step)
            continue
        trained.append(model)
        if on_member is not None:
            on_member(i, len(specs), model)
    if stopped:
        raise TrainingDiverged(stopped)
    return trained


def _open_member(folder: str, spec: MemberTrainSpec, run: dict[str, Any], *, scale: int,
                 num_res_blocks: int) -> tuple[Model, TrainingRecipe]:
    """Open or make the network of a job, and return it with its recipe.

    ``run`` holds the settings of the whole run.
    """
    asked = TrainingRecipe(network=spec.network(num_res_blocks),
                           execution=ExecutionSettings(seed=int(spec.seed)))
    model = Model(folder, scale=scale, init_weights_from=spec.init_from, **asked.model_kwargs())
    return model, spec.recipe(model.network_settings, **run)


def evaluate_member_on_records(
    folder: str,
    records_dir: str,
    *,
    subset: str | None = None,
    num_images: int = 100,
    scale: int = EUCLID.rebin,
    num_res_blocks: int = NetworkSettings.num_res_blocks,
    target_fwhm_arcsec: float = SceneSettings.target_psf_fwhm_arcsec,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """PSNR of one network on synthetic records, in the asinh space of the training metric.

    Parameters
    ----------
    folder : str
        Checkpoint folder of the network.
    records_dir : str
        Folder of the records.
    subset : str, optional
        Split of the records. Default: the test split, or the validation split without it.
    num_images : int
        How many fields to score.
    scale, num_res_blocks : int
        Architecture. A checkpoint keeps its own depth.
    target_fwhm_arcsec : float
        FWHM of the PSF of the target.
    on_progress : callable, optional
        Called as ``on_progress(done, total, label)``.

    Returns
    -------
    dict
        ``subset``, ``n_scored`` and ``psnr_stretched``, the mean over the fields in dB.
    """
    split = subset or eval_subset(records_dir)
    model = Model(folder, scale=scale, num_res_blocks=num_res_blocks)
    inputs = list(ImageSet.read(tfrecord_path(records_dir, f"dirty_{split}"), num_images=num_images))
    fwhm = validate_target_fwhm_arcsec(target_fwhm_arcsec)
    targets = {
        target.index: blur_target_array(target.data, fwhm, pixel_scale_arcsec=target.pixel_scale_arcsec)
        for target in ImageSet.read(tfrecord_path(records_dir, f"hr_{split}"),
                                    num_images=num_images)
    }
    knee = float(EUCLID["VIS"].asinh_stretch_scale_e)
    scores: list[float] = []
    for i, lr in enumerate(inputs):
        if lr.index not in targets:
            continue
        sr = model.upsample_array(np.asarray(lr.data, np.float32))
        truth = np.asarray(targets[lr.index], np.float32)
        scores.append(_psnr(np.arcsinh(sr / knee), np.arcsinh(truth / knee),
                            float(PSNR_PEAK_STRETCHED)))
        if on_progress is not None:
            on_progress(i + 1, len(inputs), f"field {lr.index}")
    return {"subset": split, "n_scored": len(scores),
            "psnr_stretched": float(np.mean(scores)) if scores else float("nan")}
