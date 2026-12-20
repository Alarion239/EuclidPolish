"""Networks of the registry: load some of them by name, run them, train new ones.

Each network is a checkpoint of :class:`~euclid_polish.model.Model` in ``<base_dir>/member_NNN/``. The
registry (:mod:`euclid_polish.ensemble_registry`) says which folders count.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from euclid_polish import ensemble_registry
from euclid_polish.config import Config

# The console and analysis scripts import these three functions from here.
from euclid_polish.ensemble_registry import default_ensemble_dir as default_ensemble_dir
from euclid_polish.ensemble_registry import member_fingerprint as member_fingerprint
from euclid_polish.ensemble_registry import member_fingerprints as member_fingerprints
from euclid_polish.ensemble_registry import member_is_starless
from euclid_polish.eval.subsets import eval_subset
from euclid_polish.image import ImageSet
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.model import Model, _checkpoint_exists
from euclid_polish.training.members import MemberTrainSpec
from euclid_polish.training.models.output_knee import learned_knee_bounds
from euclid_polish.training.origin import write_origin
from euclid_polish.training.recipe import (
    LEARNED_KNEE_BOUNDS_E,
    ExecutionSettings,
    NetworkSettings,
    TrainingRecipe,
)
from euclid_polish.training.target_blur import (
    blur_target_array,
    validate_target_fwhm_arcsec,
)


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
    """PSNR (dB) over the overlapping region; raw electrons, peak ``peak``."""
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    a, b = np.asarray(a)[:h, :w], np.asarray(b)[:h, :w]
    mse = float(np.mean((a - b) ** 2))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * np.log10(peak * peak / mse))


def _folders_of(labels: Sequence[str], folders: Sequence[str], *, starless: bool | None,
                include_universal: bool) -> list[str]:
    """The folders of the networks ``labels``, in that order, out of ``folders``.

    Raises
    ------
    ValueError
        If a label is not among them, is listed twice, or is of the other star regime.
    """
    by_name = {os.path.basename(folder): folder for folder in folders}
    names = [ensemble_registry.member_name(label) for label in labels]
    for i, name in enumerate(names):
        if name in names[:i]:
            raise ValueError(f"{name} is listed twice")
        if name not in by_name:
            kind = "an active or a universal model" if include_universal else "an active model"
            raise ValueError(f"{name} is not {kind} with a checkpoint")
        is_starless = member_is_starless(by_name[name])
        if starless is not None and is_starless != bool(starless):
            raise ValueError(f"{name} is a {'starless' if is_starless else 'starfull'} model")
    return [by_name[name] for name in names]


def _network_of(model: Model, spec: MemberTrainSpec) -> NetworkSettings:
    """The network that ``model`` really has: a checkpoint or the source of a fork overrides the spec."""
    asked = spec.network()
    learned = model._learn_output_knee
    return NetworkSettings(
        num_res_blocks=int(model._num_res_blocks),
        asinh_knee=model._asinh_knee,
        asinh_knees=model._asinh_knees,
        # A learned knee only has a starting value, which the model does not keep.
        output_knee=asked.output_knee if learned else model._output_knee,
        learn_output_knee=learned,
        icnr=asked.icnr)


class EnsembleModel:
    """Networks of the registry, loaded together and run one by one.

    Parameters
    ----------
    base_dir : str
        Folder with the ``member_NNN`` folders.
    scale, num_res_blocks : int
        Architecture of new networks. A checkpoint on disk keeps its own depth.
    labels : sequence of str, optional
        The networks to load, in this order, as ``"279"``, ``"279·psnr"`` or ``"member_279"``. Default:
        every active member.
    starless : bool, optional
        Accept only networks trained to remove the stars (True) or to keep them (False).
    include_universal : bool
        Accept the universal models of the registry as ``labels``, which must then be given.

    Raises
    ------
    ValueError
        If a label names no such network.
    """

    def __init__(self, base_dir: str, *, scale: int = Config.DEFAULT_REBIN_FACTOR,
                 num_res_blocks: int = Config.DEFAULT_NUM_RES_BLOCKS, starless: bool | None = None,
                 labels: Sequence[str] | None = None, include_universal: bool = False,
                 _models: Sequence[Model] | None = None) -> None:
        if include_universal and labels is None:
            raise ValueError("include_universal needs explicit labels")
        self.base_dir = base_dir
        self._scale = int(scale)
        self._num_res_blocks = int(num_res_blocks)
        if _models is not None:
            self._models = list(_models)
            self._labels = [f"m{i:02d}" for i in range(len(self._models))]
            return
        folders = [folder for folder in ensemble_registry.active_member_dirs(base_dir)
                   if os.path.isdir(folder) and _checkpoint_exists(folder)]
        if include_universal:
            folders += ensemble_registry.universal_member_dirs(base_dir)
        if labels is not None:
            folders = _folders_of(labels, folders, starless=starless, include_universal=include_universal)
        elif starless is not None:
            folders = [folder for folder in folders if member_is_starless(folder) == bool(starless)]
        self._models = [Model(folder, scale=self._scale, num_res_blocks=self._num_res_blocks)
                        for folder in folders]
        self._labels = [f"{os.path.basename(folder).removeprefix('member_')}·psnr" for folder in folders]

    @property
    def n_members(self) -> int:
        """How many networks are loaded."""
        return len(self._models)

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
        self,
        lr_path: str,
        hr_path: str,
        specs: Sequence[MemberTrainSpec],
        *,
        batch_size: int = 16,
        on_member: Callable[[int, int, Model], None] | None = None,
        on_diverged: Callable[[int, int, int], None] | None = None,
        **train_kwargs: Any,
    ) -> EnsembleModel:
        """Train a list of members, one after the other.

        Every new member gets an ``origin.json`` with its settings.

        Parameters
        ----------
        lr_path, hr_path : str
            Record files of the dirty and the clean training scenes.
        specs : sequence of MemberTrainSpec
            The jobs.
        batch_size : int
            Crops per step.
        on_member : callable, optional
            Called as ``on_member(i, n, model)`` when job ``i`` of ``n``, from 1, has finished.
        on_diverged : callable, optional
            Called as ``on_diverged(i, n, step)`` instead when the job gave up at ``step``.
        **train_kwargs
            Settings for all jobs, such as ``evaluate_every`` and ``lr_peak``, and further arguments of
            :meth:`Model.train <euclid_polish.model.Model.train>`, such as callbacks.

        Returns
        -------
        EnsembleModel
            Itself, holding the trained members.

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
        self._models = []
        stopped: dict[str, tuple[int, int]] = {}
        for i, spec in enumerate(specs, start=1):
            model, step = self._train_member(lr_path, hr_path, spec, run, train_kwargs)
            if step is not None:
                stopped[spec.name] = (step, int(spec.target_steps))
                if on_diverged is not None:
                    on_diverged(i, len(specs), step)
                continue
            self._models.append(model)
            if on_member is not None:
                on_member(i, len(specs), model)
        if stopped:
            raise TrainingDiverged(stopped)
        return self

    def _train_member(self, lr_path: str, hr_path: str, spec: MemberTrainSpec, run: dict[str, Any],
                      extra: dict[str, Any]) -> tuple[Model, int | None]:
        """Train one member; return it and the step at which it stopped early, None if it finished.

        ``run`` holds the settings of the run, ``extra`` other arguments of the model.
        """
        folder = os.path.join(self.base_dir, spec.name)
        created = not (os.path.isdir(folder) and _checkpoint_exists(folder))
        os.makedirs(folder, exist_ok=True)
        wanted = TrainingRecipe(network=spec.network(self._num_res_blocks),
                                execution=ExecutionSettings(seed=int(spec.seed)))
        model = Model(folder, scale=self._scale, init_weights_from=spec.init_from, **wanted.model_kwargs())
        recipe = spec.recipe(_network_of(model, spec), **run)
        if created and spec.op in ("add", "fork"):
            # A fork keeps the bounds of its source's output knee.
            bounds = learned_knee_bounds(getattr(model, "_tf_model", None)) or LEARNED_KNEE_BOUNDS_E
            write_origin(folder, recipe.to_origin(op=spec.op, forked_from=spec.forked_from,
                                                  learned_knee_bounds=bounds))
        # A continued member resumes from its best checkpoint, the one that evaluation uses. The latest one
        # may come from a stretch without progress.
        stopped_at = model.train(
            lr_path, hr_path, resume_track="psnr" if spec.op == "continue" else "latest",
            **recipe.train_kwargs(), **extra)
        return model, stopped_at


def evaluate_member_on_records(
    folder: str,
    records_dir: str,
    *,
    subset: str | None = None,
    num_images: int = 100,
    scale: int = Config.DEFAULT_REBIN_FACTOR,
    num_res_blocks: int = Config.DEFAULT_NUM_RES_BLOCKS,
    target_fwhm_arcsec: float = Config.TARGET_PSF_FWHM_ARCSEC,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """PSNR of one network on synthetic records, in the asinh space of the training metric.

    The target is the sky with its stars, or without them for a starless network.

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
    target_kind = "clean" if member_is_starless(folder) else "hr"
    inputs = list(ImageSet.read(tfrecord_path(records_dir, f"dirty_{split}"), num_images=num_images))
    fwhm = validate_target_fwhm_arcsec(target_fwhm_arcsec)
    targets = {
        target.index: blur_target_array(target.data, fwhm, pixel_scale_arcsec=target.pixel_scale_arcsec)
        for target in ImageSet.read(tfrecord_path(records_dir, f"{target_kind}_{split}"),
                                    num_images=num_images)
    }
    knee = float(Config.STRETCH_SCALE_E)
    scores: list[float] = []
    for i, lr in enumerate(inputs):
        if lr.index not in targets:
            continue
        sr = model.upsample_array(np.asarray(lr.data, np.float32))
        truth = np.asarray(targets[lr.index], np.float32)
        scores.append(_psnr(np.arcsinh(sr / knee), np.arcsinh(truth / knee),
                            float(Config.PSNR_PEAK_STRETCHED)))
        if on_progress is not None:
            on_progress(i + 1, len(inputs), f"field {lr.index}")
    return {"subset": split, "n_scored": len(scores),
            "psnr_stretched": float(np.mean(scores)) if scores else float("nan")}
