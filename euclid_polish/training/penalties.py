"""The penalties that the training objective adds to the loss."""

from __future__ import annotations

from dataclasses import dataclass

import tensorflow as tf

from euclid_polish.training.brightness import BrightnessConsistency
from euclid_polish.training.equivariance import RealEquivariance, ramp_weight
from euclid_polish.training.isotropy import MultiScaleIsotropy, ResidualIsotropy
from euclid_polish.training.window import Window


@dataclass(frozen=True, kw_only=True, eq=False)
class Penalties:
    """The penalties of a run and their weights. The parameters are those of
    :class:`~euclid_polish.training.trainer.Trainer`.

    Parameters
    ----------
    nonneg_weight : float
        Weight of ``mean(relu(-SR))``.
    isotropy : ResidualIsotropy or MultiScaleIsotropy, optional
    isotropy_weight : float
    brightness : BrightnessConsistency, optional
    equivariance : RealEquivariance, optional
    equivariance_weight : float
    equivariance_ramp : (int, int)
        Steps at which the weight leaves 0 and at which it is full.

    Raises
    ------
    ValueError
        If the equivariance weight is negative or its ramp goes backwards.
    """

    nonneg_weight: float = 0.0
    isotropy: ResidualIsotropy | MultiScaleIsotropy | None = None
    isotropy_weight: float = 0.0
    brightness: BrightnessConsistency | None = None
    equivariance: RealEquivariance | None = None
    equivariance_weight: float = 0.0
    equivariance_ramp: tuple[int, int] = (0, 0)

    def __post_init__(self) -> None:
        if not float(self.equivariance_weight) >= 0.0:
            raise ValueError(f"equivariance_weight must be non-negative, got {self.equivariance_weight!r}")
        start, full = (int(v) for v in self.equivariance_ramp)
        if not 0 <= start <= full:
            raise ValueError(f"equivariance_ramp must be 0 <= start <= full, got {self.equivariance_ramp!r}")

    def check_inputs(self, *, raw_batches: bool, output_electrons: bool) -> None:
        """Raise a ValueError if a penalty needs electrons that the step does not have.

        Parameters
        ----------
        raw_batches : bool
            The training batches are in electrons.
        output_electrons : bool
            The network outputs electrons.
        """
        for name, penalty in (("isotropy", self.isotropy), ("brightness", self.brightness)):
            if penalty is not None and not (raw_batches and output_electrons):
                raise ValueError(f"the {name} penalty compares electrons: it needs raw batches "
                                 "(batch_stretch) and a model that outputs electrons")
        if self.equivariance is not None and not output_electrons:
            raise ValueError("the equivariance penalty compares electron outputs: it needs "
                             "a model that outputs electrons")

    def equivariance_weight_at(self, step: tf.Tensor | int) -> tf.Tensor:
        """Return the weight of the equivariance penalty at ``step``."""
        return ramp_weight(step, self.equivariance_weight, *self.equivariance_ramp)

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
        if self.brightness is not None:
            lines.append("  brightness consistency: × stop_gradient(loss), " + self.brightness.describe())
        if self.equivariance is not None:
            start, full = self.equivariance_ramp
            lines.append(f"  real-sky equivariance: λ={self.equivariance_weight:g} "
                         f"(ramp steps {start}→{full}), " + self.equivariance.describe())
        return lines

    def status(self, window: Window, step: int, band_names: tuple[str, ...]) -> str:
        """Return what the line of a validation says about the penalties, empty without any."""
        text = ""
        if self.isotropy is not None:
            averages = " ".join(f"{band} {float(excess):.4f}" for band, excess in
                                zip(band_names, self.isotropy.excess(), strict=False))
            scales = f"; {self.isotropy.summary()}" if isinstance(self.isotropy, MultiScaleIsotropy) else ""
            text += f", isotropy penalty {window.isotropy:.4f} (moving average {averages}{scales})"
        if self.brightness is not None:
            text += f", brightness penalty {window.brightness:.4g}"
        if self.equivariance is not None:
            weight = float(self.equivariance_weight_at(step))
            text += f", equivariance penalty {window.equivariance:.4g} (λ {weight:.3g})"
        return text
