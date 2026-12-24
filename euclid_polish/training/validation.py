"""The scores of a validation, and the training log that keeps them.

The names of the columns are the format of ``training_log.csv``, which the console and resumed runs read.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import tensorflow as tf
from tqdm import tqdm

from euclid_polish.instrument import EUCLID
from euclid_polish.training.full_loss import FullLossParts
from euclid_polish.training.models.output_knee import learned_output_knees
from euclid_polish.training.steps import GRAD_CLIP_NORM
from euclid_polish.training.window import Window

#: PSNR of every Euclid band. They do not decide which checkpoint is kept.
PER_BAND_PSNR_COLUMNS = tuple(
    f"psnr_{name.lower()}" for name in EUCLID.band_names
)
#: Prefix of these columns for an instrument with other bands.
OTHER_BAND_PSNR_PREFIX = "psnr_band_"
TRAINING_LOG_COLUMNS = (
    "step", "wall_time",
    # The training loss, averaged since the last validation.
    "loss",
    "psnr_stretched", "psnr_raw",
    *PER_BAND_PSNR_COLUMNS,
    "gnorm_avg", "gnorm_max", "clip_norm", "duration_s",
    # The mean absolute error of the stretched validation images, which the checkpoints in ``loss_best/``
    # follow. It is not the full loss. The name is part of the file format.
    "combined_loss",
    # "1" on the row that a resumed run writes before its first step: the score of the restored checkpoint on
    # the validation set of this run, which new checkpoints have to beat. Empty on the other rows.
    "is_baseline",
)
#: Columns that a run with a full loss has after the others: the full loss, which decides which checkpoint is
#: the best one, and its parts, multiplied by their final weights, whose sum it is. A part is empty in a run
#: without that term.
FULL_LOSS_COLUMNS = ("full_loss",
                     *(f"full_loss_{part}" for part in FullLossParts._fields if part != "real_grid"))
#: One more, in a run with the grid penalty.
REAL_GRID_COLUMN = "full_loss_real_grid"


def full_loss_columns(*, real_grid: bool) -> tuple[str, ...]:
    """Return the columns of a run with a full loss, whose log keeps its columns without the grid penalty."""
    return (*FULL_LOSS_COLUMNS, REAL_GRID_COLUMN) if real_grid else FULL_LOSS_COLUMNS


class Scores(NamedTuple):
    """The scores of one validation.

    ``psnr_stretched`` and ``psnr_raw`` are in dB, of stretched images and of electrons. ``psnr_bands`` holds
    the columns of the log with the PSNR of every band. ``combined_loss`` is the mean absolute error of the
    stretched images. ``full_loss`` is None in a run that selects by PSNR.
    """

    psnr_stretched: float
    psnr_raw: float
    psnr_bands: dict[str, float | str]
    combined_loss: float
    full_loss: FullLossParts | None = None


class ScoreReader:
    """Turn the metrics of a validation into :class:`Scores`, and print those of the knees.

    Parameters
    ----------
    model : tf.keras.Model
        Its learned output knees are printed, if it has any.
    band_names : sequence of str
    knees : tuple of float, optional
        Electrons. Input knees of a network that reads several.
    full_loss : bool
        The run measures its full loss.
    real_grid : bool
        The full loss has the grid penalty.

    Attributes
    ----------
    log_columns : tuple of str
        Columns of the training log with these bands.
    """

    def __init__(self, model: tf.keras.Model, band_names: Sequence[str],
                 knees: tuple[float, ...] | None, *, full_loss: bool = False,
                 real_grid: bool = False) -> None:
        self._model = model
        self._knees = knees
        self.band_names = tuple(band_names)
        # The console reads the four columns of Euclid, so they are there even if the network has fewer bands.
        # Other bands have columns under their own names, with a prefix that keeps them apart from "psnr_raw".
        euclid = set(self.band_names) <= set(EUCLID.band_names)
        self._column_of = {name: f"psnr_{name.lower()}" if euclid else OTHER_BAND_PSNR_PREFIX + name
                           for name in self.band_names}
        self._psnr_columns = PER_BAND_PSNR_COLUMNS if euclid else tuple(self._column_of.values())
        first = TRAINING_LOG_COLUMNS.index(PER_BAND_PSNR_COLUMNS[0])
        self.log_columns = (*TRAINING_LOG_COLUMNS[:first], *self._psnr_columns,
                            *TRAINING_LOG_COLUMNS[first + len(PER_BAND_PSNR_COLUMNS):],
                            *(full_loss_columns(real_grid=real_grid) if full_loss else ()))

    def read(self, metrics: Mapping[str, tf.Tensor], full_loss: FullLossParts | None = None) -> Scores:
        """Return the scores in ``metrics``, the result of
        :meth:`Trainer.evaluate <euclid_polish.training.trainer.Trainer.evaluate>`, and the full loss."""
        psnr_bands: dict[str, float | str] = dict.fromkeys(self._psnr_columns, "")
        per_band = metrics.get("psnr_band_stretched")
        if per_band is not None:
            # Older networks return VIS alone, the first band.
            for name, psnr in zip(self.band_names, per_band.numpy(), strict=False):
                psnr_bands[self._column_of[name]] = float(psnr)
        per_knee = metrics.get("psnr_knee")
        if per_knee is not None and self._knees:
            tqdm.write("  per-knee PSNR (dB): " + " | ".join(
                f"{q:g} e⁻ {float(psnr):.2f}"
                for q, psnr in zip(self._knees, per_knee.numpy(), strict=True)))
        learned = learned_output_knees(self._model)
        if learned is not None:
            tqdm.write("  learned output knee (e⁻): " + " | ".join(
                f"{band} {float(q):.3g}" for band, q in zip(self.band_names, learned, strict=False)))
        return Scores(
            psnr_stretched=float(metrics["psnr_stretched"].numpy()),
            psnr_raw=float(metrics["psnr_raw"].numpy()),
            psnr_bands=psnr_bands,
            combined_loss=float(metrics["mae_stretched"].numpy()),
            full_loss=full_loss)


def log_row(step: int, scores: Scores, window: Window | None, duration_s: float | None) -> dict[str, Any]:
    """Return one row of the training log.

    Parameters
    ----------
    step : int
    scores : Scores
    window : Window or None
        The steps since the last validation. None on the row of a resumed run's baseline, whose columns about
        training stay empty.
    duration_s : float or None
        Seconds since the last validation.
    """
    row = {
        "step": int(step),
        "wall_time": time.time(),
        "loss": "" if window is None else window.loss,
        "psnr_stretched": scores.psnr_stretched,
        "psnr_raw": scores.psnr_raw,
        **scores.psnr_bands,
        "gnorm_avg": "" if window is None else window.gnorm_avg,
        "gnorm_max": "" if window is None else window.gnorm_max,
        "clip_norm": GRAD_CLIP_NORM,
        "duration_s": "" if duration_s is None else duration_s,
        "combined_loss": scores.combined_loss,
        "is_baseline": "1" if window is None else "",
    }
    if scores.full_loss is not None:
        *parts, real_grid = scores.full_loss
        values = ("" if part is None else part for part in parts)
        row |= zip(FULL_LOSS_COLUMNS, (scores.full_loss.total, *values), strict=True)
        if real_grid is not None:
            row[REAL_GRID_COLUMN] = real_grid
    return row
