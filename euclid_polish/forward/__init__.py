"""Forward models: what a telescope delivers of a clean scene.

* :class:`ForwardModel` is built from parts: a PSF, a noise model and a list of artifacts, for any
  instrument. The parts are in :mod:`~euclid_polish.forward.noise` and
  :mod:`~euclid_polish.forward.artifacts`.
* :class:`EuclidForwardModel` is the calibrated Euclid pipeline behind the same interface.

Both are an :class:`ObservationModel`: ``observe(scene, rng=...)`` returns an :class:`Observation`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from euclid_polish._lazy import attach

if TYPE_CHECKING:
    from euclid_polish.forward.base import Observation as Observation
    from euclid_polish.forward.base import ObservationModel as ObservationModel
    from euclid_polish.forward.euclid import EuclidForwardModel as EuclidForwardModel
    from euclid_polish.forward.euclid import observation_config as observation_config
    from euclid_polish.forward.model import ForwardModel as ForwardModel
    from euclid_polish.forward.recipes import RECIPES as RECIPES

__getattr__, __dir__, __all__ = attach(__name__, {
    "base": ["Observation", "ObservationModel"],
    "model": ["ForwardModel"],
    "euclid": ["EuclidForwardModel", "observation_config"],
    "recipes": ["RECIPES"],
})
# ``noise`` and ``artifacts`` are submodules: ``from euclid_polish.forward import noise`` finds them as such.
