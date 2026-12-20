"""The swappable parts of a forward model: the interfaces of noise and artifacts.

:class:`NoiseModel` and :class:`Artifact` both work in two steps. ``draw`` makes the random choices of one
scene, ``apply`` uses them. What was drawn can so be looked at, stored and tested on its own.

The parts themselves are in :mod:`euclid_polish.forward.noise` and :mod:`euclid_polish.forward.artifacts`.
The interfaces are here, below them, because
:class:`~euclid_polish.sky.observation.observation_simulator.ObservationSimulator` accepts the same parts.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish.instrument import Band, Instrument

#: Standard deviation of a Gaussian over its median absolute deviation.
_SIGMA_PER_MAD = 1.4826


class NoiseModel(ABC):
    """Noise of the delivered image, made band by band.

    Examples
    --------
    >>> class FlickerNoise(NoiseModel):
    ...     def draw(self, shape, instrument, rng):
    ...         return rng.uniform(0.5, 2.0)               # one level for all bands of the scene
    ...
    ...     def apply(self, signal_e, band, state, rng):
    ...         return signal_e + 10.0 * state * rng.standard_normal(signal_e.shape)
    """

    def draw(self, shape: tuple[int, int], instrument: Instrument, rng: np.random.Generator) -> Any:
        """Draw what all bands of one scene share, for example the depth.

        Parameters
        ----------
        shape : tuple of int
            ``(H, W)`` of the LR grid.
        instrument : Instrument
            The bands that will be asked for.
        rng : numpy.random.Generator
            Random source.

        Returns
        -------
        object
            Passed to :meth:`apply` as ``state``. This default returns None.
        """
        return None

    @abstractmethod
    def apply(
        self, signal_e: np.ndarray, band: Band, state: Any, rng: np.random.Generator
    ) -> np.ndarray:
        """Return one band with noise.

        Parameters
        ----------
        signal_e : ndarray, shape (H, W), float32, electrons per LR pixel
            The noiseless observation above the sky. Read only.
        band : Band
            The band, with its exposure time and detector.
        state : object
            What :meth:`draw` returned for this scene.
        rng : numpy.random.Generator
            Random source.

        Returns
        -------
        ndarray, shape (H, W), electrons per LR pixel
            Signal plus noise, with the sky level subtracted.
        """


@dataclass(frozen=True)
class SceneContext:
    """What an artifact may look at before it decides where to strike.

    Parameters
    ----------
    lr : ndarray, shape (H, W, C), float32, electrons per LR pixel
        The observation as the earlier parts left it. Read only.
    signal : ndarray, shape (H, W, C), float32, electrons per LR pixel
        The noiseless observation: scene and stars after PSF and rebinning. Read only.
    instrument : Instrument
        Names and properties of the bands, in channel order.
    noise_sigma_e : ndarray, shape (C,), electrons per LR pixel
        Scatter of single pixels around ``signal`` in each band, before any artifact of the list. 0 without
        noise.
    """

    lr: np.ndarray
    signal: np.ndarray
    instrument: Instrument
    noise_sigma_e: np.ndarray


class Artifact(ABC):
    """A defect of the delivered image that the noise does not explain.

    An artifact speaks through pixel values alone. Pixels it destroys are set to 0, which marks missing
    data in the mosaics. The model decides with :attr:`prob` whether a scene gets the artifact; a subclass
    need not care.

    Attributes
    ----------
    prob : float
        Probability that a scene gets this artifact, in [0, 1].

    Examples
    --------
    >>> @dataclass(frozen=True)
    ... class DeadColumn(Artifact):
    ...     prob: float = 1.0
    ...
    ...     def draw(self, context, rng):
    ...         return int(rng.integers(context.lr.shape[1]))
    ...
    ...     def apply(self, lr, drawn):
    ...         lr[:, drawn] = 0.0
    ...         return lr
    """

    prob: float = 1.0

    @abstractmethod
    def draw(self, context: SceneContext, rng: np.random.Generator) -> Any:
        """Make the random choices for one scene. The result is passed to :meth:`apply`."""

    @abstractmethod
    def apply(self, lr: np.ndarray, drawn: Any) -> np.ndarray:
        """Return the observation with the artifact.

        Parameters
        ----------
        lr : ndarray, shape (H, W, C), float32, electrons per LR pixel
            The observation. It may be changed in place.
        drawn : object
            What :meth:`draw` returned.

        Returns
        -------
        ndarray, shape (H, W, C), electrons per LR pixel
        """


def check_artifacts(artifacts: Iterable[Artifact]) -> tuple[Artifact, ...]:
    """Return the artifacts as a tuple after checking their types and probabilities.

    Raises
    ------
    TypeError
        If an item is not an :class:`Artifact`.
    ValueError
        If a ``prob`` is outside [0, 1].
    """
    if isinstance(artifacts, Artifact):
        raise TypeError(f"artifacts must be a list, got one {type(artifacts).__name__}; put it in a list")
    checked = tuple(artifacts)
    for artifact in checked:
        if not isinstance(artifact, Artifact):
            hint = "; make an instance of it" if isinstance(artifact, type) else ""
            raise TypeError(f"every artifact must be an Artifact, got {artifact!r}{hint}")
        if not 0.0 <= float(artifact.prob) <= 1.0:
            raise ValueError(f"{type(artifact).__name__}.prob must be in [0, 1], got {artifact.prob!r}")
    return checked


def check_noise(noise: NoiseModel) -> NoiseModel:
    """Return ``noise`` if it is a :class:`NoiseModel`, else raise TypeError."""
    if not isinstance(noise, NoiseModel):
        raise TypeError(f"noise must be a NoiseModel, such as GaussianNoise(sigma_e=30.0), got {noise!r}")
    return noise


def pixel_scatter(residual: np.ndarray) -> float:
    """Standard deviation of the pixels of a 2-D residual, unmoved by a few outliers."""
    centre = float(np.median(residual))
    return _SIGMA_PER_MAD * float(np.median(np.abs(residual - centre)))


def apply_noise(
    noise: NoiseModel, signal_e: np.ndarray, band: Band, state: Any, rng: np.random.Generator
) -> np.ndarray:
    """Run :meth:`NoiseModel.apply` on one band and check the shape of its result.

    Returns
    -------
    ndarray, shape (H, W), float32, electrons per LR pixel
    """
    observed = np.asarray(noise.apply(_read_only(signal_e), band, state, rng), np.float32)
    if observed.shape != signal_e.shape:
        raise ValueError(f"{type(noise).__name__}.apply returned shape {observed.shape} for band "
                         f"{band.name!r}, expected {signal_e.shape}")
    return observed


def apply_artifacts(
    lr: np.ndarray,
    signal: np.ndarray,
    artifacts: Sequence[Artifact],
    instrument: Instrument,
    rng: np.random.Generator,
) -> np.ndarray:
    """Give one observation its artifacts, in list order.

    Every artifact draws from its own child of ``rng``. A change to one, or a new one at the end of the
    list, so leaves the draws of the others as they were.

    Parameters
    ----------
    lr : ndarray, shape (H, W, C), float32, electrons per LR pixel
        The noisy observation. It may be changed in place.
    signal : ndarray, shape (H, W, C), float32, electrons per LR pixel
        The noiseless observation.
    artifacts : sequence of Artifact
        What to apply, as returned by :func:`check_artifacts`.
    instrument : Instrument
        The bands.
    rng : numpy.random.Generator
        Random source. Its own state does not advance.

    Returns
    -------
    ndarray, shape (H, W, C), float32, electrons per LR pixel
    """
    if not artifacts:
        return lr
    sigma = np.array([pixel_scatter(lr[..., k] - signal[..., k]) for k in range(lr.shape[-1])])
    for artifact, child in zip(artifacts, rng.spawn(len(artifacts)), strict=True):
        if child.random() >= artifact.prob:
            continue
        context = SceneContext(_read_only(lr), _read_only(signal), instrument, sigma)
        changed = np.asarray(artifact.apply(lr, artifact.draw(context, child)), np.float32)
        if changed.shape != lr.shape:
            raise ValueError(f"{type(artifact).__name__}.apply returned shape {changed.shape}, "
                             f"expected {lr.shape}; it must return the image")
        lr = changed
    return lr


def _read_only(array: np.ndarray) -> np.ndarray:
    view = array.view()
    view.flags.writeable = False
    return view
