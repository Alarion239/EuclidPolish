"""Train a network in one call: data in, :class:`~euclid_polish.inference.SuperResolver` out."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import Any

import tensorflow as tf

from euclid_polish.inference import SuperResolver, load_model
from euclid_polish.model import Model
from euclid_polish.training.data import TrainingData
from euclid_polish.training.recipe import TrainingRecipe

__all__ = ["train"]


def train(
    data: TrainingData,
    out_dir: str | os.PathLike[str],
    *,
    recipe: TrainingRecipe | None = None,
    resume: bool = False,
    step_callback: Callable[[int, int], None] | None = None,
    eval_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> SuperResolver:
    """Train a network on ``data`` and return the one with the lowest full loss on the validation images, or
    with the highest PSNR if the recipe has ``checkpoint_metric="psnr"``.

    The network reads and returns the bands of ``data.instrument`` and magnifies by ``data.scale``. Progress
    is printed, and every validation adds a row to ``training_log.csv`` in ``out_dir``.

    Parameters
    ----------
    data : TrainingData
        Where the examples come from: :class:`~euclid_polish.training.data.SimulatedPairs`,
        :class:`~euclid_polish.training.data.ArrayPairs`, :class:`~euclid_polish.training.data.RecordPairs` or
        a class of your own.
    out_dir : path
        Folder of the run, made if it does not exist. ``load_model(out_dir)`` reads the result back, also in
        another process and while training still runs.
    recipe : TrainingRecipe, optional
        All settings of the network, the loss and the schedule. Default: :meth:`TrainingRecipe.small
        <euclid_polish.training.recipe.TrainingRecipe.small>`. Its settings of the scenes and of the simulated
        observation, such as the crop size, have no effect, because ``data`` decides them.
    resume : bool
        Continue the run in ``out_dir`` up to ``recipe.schedule.steps``, or start it if it has no checkpoint
        yet. It goes on from the last validation, and draws other examples than at its start.
    step_callback : callable, optional
        Called as ``step_callback(step, steps)`` every 50 steps.
    eval_callback : callable, optional
        Called after each validation with its row of the log, for example
        ``{"step": 200, "loss": ..., "psnr_stretched": ...}``.

    Returns
    -------
    SuperResolver
        Call it with an image. It holds the best weights; those of the last step are in ``out_dir/final``.

    Raises
    ------
    FileExistsError
        If ``out_dir`` is not empty and ``resume`` is False.
    ValueError
        If the recipe does not fit the data or the run in ``out_dir``, or would never validate.
    RuntimeError
        If no validation gave a usable score, so that there is no best network.

    Notes
    -----
    A run with ``recipe.execution.seed`` set gives the same network again on the same machine, as long as the
    data is drawn from its seed. On a GPU that also needs ``recipe.execution.deterministic``.

    Examples
    --------
    Train on pairs in memory, here of random blobs in one band:

    >>> import numpy as np
    >>> from euclid_polish.instrument import Band, Instrument
    >>> from euclid_polish.training.data import ArrayPairs
    >>> band = Band.simple("r", 0.2, psf_fwhm_arcsec=0.7, zeropoint_ab=28.1, exposure_time_s=300.0)
    >>> camera = Instrument("MyCam", (band,), lr_scale_arcsec=0.2, hr_scale_arcsec=0.1)
    >>> hr = 100 * np.random.default_rng(0).random((10, 32, 32, 1))
    >>> lr = hr.reshape(10, 16, 2, 16, 2, 1).sum(axis=(2, 4))
    >>> data = ArrayPairs(lr, hr, validation=2, hr_crop=16, instrument=camera)
    >>> model = train(data, "runs/blobs", recipe=TrainingRecipe.small(steps=200))    # doctest: +SKIP
    >>> model(lr[0]).shape                                                          # doctest: +SKIP
    (32, 32, 1)
    """
    recipe = TrainingRecipe.small() if recipe is None else recipe
    folder = os.fspath(out_dir)
    if not resume and os.path.isdir(folder) and os.listdir(folder):
        raise FileExistsError(f"{os.path.abspath(folder)} is not empty; pass resume=True to continue the run "
                              "in it, or choose another folder")
    schedule = recipe.schedule
    if schedule.evaluate_every > schedule.steps:
        raise ValueError(f"evaluate_every={schedule.evaluate_every} is more than steps={schedule.steps}, so "
                         "no network would be validated and kept; lower it with "
                         "recipe.replace(evaluate_every=...)")
    model = Model(folder, instrument=data.instrument, **recipe.model_kwargs())
    model.train(data=data, recipe=recipe, step_callback=step_callback, eval_callback=eval_callback)
    if tf.train.latest_checkpoint(folder) is None:
        raise RuntimeError(f"no validation gave a usable score, so {folder} holds no best network; see "
                           f"{os.path.join(folder, 'training_log.csv')}, and check the data for extreme "
                           "values or lower the learning rate")
    return load_model(folder)
