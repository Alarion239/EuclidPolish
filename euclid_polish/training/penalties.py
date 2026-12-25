"""The penalties that the training objective adds to the loss."""

from __future__ import annotations

from dataclasses import dataclass

import tensorflow as tf

from euclid_polish.training.equivariance import RealEquivariance, ramp_weight
from euclid_polish.training.isotropy import MultiScaleIsotropy, ResidualIsotropy
from euclid_polish.training.real_grid import RealGrid
from euclid_polish.training.teacher import Teacher
from euclid_polish.training.window import Window


@dataclass(frozen=True, kw_only=True, eq=False)
class Penalties:
    """The penalties of a run and their weights.

    Parameters
    ----------
    nonneg_weight : float
        Weight of ``mean(relu(-SR))``, against negative flux. Negative values become rare, not impossible.
        0: a penalty also forbids the small negative ringing of a sharp deconvolution, which steers the
        network to a blurrier solution.
    isotropy : ResidualIsotropy or MultiScaleIsotropy, optional
        Penalty on errors that prefer a direction (:mod:`euclid_polish.training.isotropy`).
    isotropy_weight : float
    equivariance : RealEquivariance, optional
        Penalty on real sky (:mod:`euclid_polish.training.equivariance`).
    equivariance_weight : float
    equivariance_ramp : (int, int)
        Steps at which the weight leaves 0 and at which it is full. ``(0, 0)``: full from the start.
    equivariance_every : int
        Only every so many steps the penalty is computed, with a weight as many times larger.
    real_grid : RealGrid, optional
        Penalty on rows and columns in the output on the crops of the equivariance penalty
        (:mod:`euclid_polish.training.real_grid`). It follows the ramp and the steps of that penalty.
    real_grid_weight : float
    teacher : Teacher, optional
        What the equivariance penalty compares the results with (:mod:`euclid_polish.training.teacher`). None:
        with each other.

    Raises
    ------
    ValueError
        If the equivariance weight is negative, its ramp goes backwards or its steps are not positive, or if
        the grid penalty or the teacher has no equivariance penalty to go with.
    """

    nonneg_weight: float = 0.0
    isotropy: ResidualIsotropy | MultiScaleIsotropy | None = None
    isotropy_weight: float = 0.0
    equivariance: RealEquivariance | None = None
    equivariance_weight: float = 0.0
    equivariance_ramp: tuple[int, int] = (0, 0)
    equivariance_every: int = 1
    real_grid: RealGrid | None = None
    real_grid_weight: float = 0.0
    teacher: Teacher | None = None

    def __post_init__(self) -> None:
        if not float(self.equivariance_weight) >= 0.0:
            raise ValueError(f"equivariance_weight must be non-negative, got {self.equivariance_weight!r}")
        start, full = (int(v) for v in self.equivariance_ramp)
        if not 0 <= start <= full:
            raise ValueError(f"equivariance_ramp must be 0 <= start <= full, got {self.equivariance_ramp!r}")
        if int(self.equivariance_every) < 1:
            raise ValueError(f"equivariance_every must be at least 1, got {self.equivariance_every!r}")
        if self.real_grid is not None and (self.equivariance is None or not self.equivariance_weight > 0):
            raise ValueError("the real_grid penalty judges the crops of the equivariance penalty, "
                             "which is off")
        if self.teacher is not None and self.equivariance is None:
            raise ValueError("the teacher is for the crops of the equivariance penalty, which is off")

    def check_inputs(self, *, raw_batches: bool, output_electrons: bool) -> None:
        """Raise a ValueError if a penalty needs electrons that the step does not have.

        Parameters
        ----------
        raw_batches : bool
            The training batches are in electrons.
        output_electrons : bool
            The network outputs electrons.
        """
        if self.isotropy is not None and not (raw_batches and output_electrons):
            raise ValueError("the isotropy penalty compares electrons: it needs raw batches "
                             "(batch_stretch) and a model that outputs electrons")
        if self.equivariance is not None and not output_electrons:
            raise ValueError("the equivariance penalty compares electron outputs: it needs "
                             "a model that outputs electrons")

    def equivariance_weight_at(self, step: tf.Tensor | int) -> tf.Tensor:
        """Return the weight of the equivariance penalty at ``step``."""
        weight = ramp_weight(step, self.equivariance_weight, *self.equivariance_ramp)
        every = int(self.equivariance_every)
        if every == 1:
            return weight
        return tf.where(tf.math.floormod(tf.cast(step, tf.int64), every) == 0, float(every) * weight, 0.0)

    @property
    def real_grid_share(self) -> float:
        """float : Weight of the grid penalty in units of that of the equivariance penalty."""
        return 0.0 if self.real_grid is None else self.real_grid_weight / self.equivariance_weight

    def add_nonneg(self, loss: tf.Tensor, sr: tf.Tensor) -> tf.Tensor:
        """Add ``nonneg_weight * mean(relu(-SR))`` of the stretched output to the loss."""
        if self.nonneg_weight > 0:
            return loss + self.nonneg_weight * tf.reduce_mean(tf.nn.relu(-sr))
        return loss

    def describe(self) -> list[str]:
        """Return one line per penalty, for the start of a run."""
        lines = []
        if self.isotropy is not None:
            iso = self.isotropy
            lines.append(f"  residual isotropy penalty: λ={self.isotropy_weight:g}, knee {iso.knee_e:g} e⁻, "
                         f"{iso.describe()}, moving average {iso.decay:g}, tolerance {iso.tolerance:g}")
        if self.equivariance is not None:
            start, full = self.equivariance_ramp
            every = self.equivariance_every
            seldom = f"every {every} steps at {every} times the weight, " if every > 1 else ""
            lines.append(f"  real-sky equivariance: λ={self.equivariance_weight:g} "
                         f"(ramp steps {start}→{full}), {seldom}" + self.equivariance.describe())
        if self.teacher is not None:
            lines.append("  real-sky equivariance: " + self.teacher.describe())
        if self.real_grid is not None:
            lines.append(f"  real-sky grid: λ={self.real_grid_weight:g}, on the same crops and steps, "
                         + self.real_grid.describe())
        return lines

    def status(self, window: Window, step: int, band_names: tuple[str, ...]) -> str:
        """Return what the line of a validation says about the penalties, empty without any."""
        text = ""
        if self.isotropy is not None:
            averages = " ".join(f"{band} {float(excess):.4f}" for band, excess in
                                zip(band_names, self.isotropy.excess(), strict=False))
            scales = f"; {self.isotropy.summary()}" if isinstance(self.isotropy, MultiScaleIsotropy) else ""
            text += f", isotropy penalty {window.isotropy:.4f} (moving average {averages}{scales})"
        if self.equivariance is not None:
            weight = float(ramp_weight(step, self.equivariance_weight, *self.equivariance_ramp))
            text += f", equivariance penalty {window.equivariance:.4g} (λ {weight:.3g})"
        if self.real_grid is not None:
            text += f", grid penalty {window.real_grid:.4g} (excess {self.real_grid.summary()})"
        return text
