"""EuclidPolish: super-resolution of Euclid images, with swappable optics, noise and artifacts.

Images are ``(H, W, C)`` float32 arrays in electrons summed over the exposure stack. For Euclid the bands are
VIS, Y_E, J_E, H_E; the observed grid is 0.10 arcsec per pixel and the restored grid 0.05.

**Super-resolve an observation**

>>> import euclid_polish as ep
>>> model = ep.load_model("path/to/model")  # doctest: +SKIP
>>> image = ep.read_euclid_cutouts({"VIS": "vis.fits", "Y_E": "y.fits", "J_E": "j.fits", "H_E": "h.fits"})
... # doctest: +SKIP
>>> model(image).save_fits("sr.fits")  # doctest: +SKIP

**Simulate what a telescope delivers**, with your own PSF, noise or artifacts

>>> forward = ep.ForwardModel(
...     psf={band: ep.PSF.from_fits(f"{band}.fits") for band in ep.EUCLID.band_names},
...     noise=ep.noise.GaussianNoise(sigma_e=30.0),
...     artifacts=[ep.artifacts.CosmicRays(rate=1e-4)],
...     instrument=ep.EUCLID,
... )  # doctest: +SKIP
>>> scene = ep.SersicScenes().draw(rng=42)  # random galaxies, no data files needed
>>> observation = forward.observe(scene, rng=42)  # .lr, .truth  # doctest: +SKIP

``EuclidForwardModel`` is the calibrated Euclid pipeline behind the same interface.

**Train a network** on your scenes, or on your pairs with ``ArrayPairs``

>>> data = ep.SimulatedPairs(ep.SersicScenes(), forward, validation=8)  # doctest: +SKIP
>>> model = ep.train(data, "runs/mine", recipe=ep.TrainingRecipe.small(steps=2_000))  # doctest: +SKIP

**Say where this machine keeps its data**: in ``EUCLID_POLISH_*`` variables, or in code

>>> with ep.settings_context(data_dir="/scratch/data"):
...     ep.get_settings().path("euclid_psf_dir")
'/scratch/data/euclid_psf'

The guides are in ``docs/index.md`` of the repository, runnable scripts in ``examples/``.

Every name loads on first use: ``import euclid_polish`` imports neither TensorFlow nor Matplotlib.
"""

from __future__ import annotations

import sys
import warnings
from importlib import import_module
from typing import TYPE_CHECKING, Any

from euclid_polish import _moved
from euclid_polish._lazy import attach

# Old import paths of moved modules resolve from the first import of the package on.
_moved.install()

if TYPE_CHECKING:
    from euclid_polish.config import Config as Config
    from euclid_polish.forward import EuclidForwardModel as EuclidForwardModel
    from euclid_polish.forward import ForwardModel as ForwardModel
    from euclid_polish.forward import Observation as Observation
    from euclid_polish.forward import artifacts as artifacts
    from euclid_polish.forward import noise as noise
    from euclid_polish.image import Image as Image
    from euclid_polish.image.euclid import read_euclid_cutouts as read_euclid_cutouts
    from euclid_polish.inference import ModelSpec as ModelSpec
    from euclid_polish.inference import SuperResolver as SuperResolver
    from euclid_polish.inference import load_model as load_model
    from euclid_polish.instrument import EUCLID as EUCLID
    from euclid_polish.instrument import Band as Band
    from euclid_polish.instrument import Instrument as Instrument
    from euclid_polish.psf import PSF as PSF
    from euclid_polish.psf import PSFSet as PSFSet
    from euclid_polish.psf.model import PSFModel as PSFModel
    from euclid_polish.psf.model import as_psf_model as as_psf_model
    from euclid_polish.settings import Settings as Settings
    from euclid_polish.settings import get_settings as get_settings
    from euclid_polish.settings import settings_context as settings_context
    from euclid_polish.sky.generation.sersic_scenes import SersicScenes as SersicScenes
    from euclid_polish.training.api import train as train
    from euclid_polish.training.data import ArrayPairs as ArrayPairs
    from euclid_polish.training.data import RecordPairs as RecordPairs
    from euclid_polish.training.data import SimulatedPairs as SimulatedPairs
    from euclid_polish.training.recipe import TrainingRecipe as TrainingRecipe

# The build reads this line without importing the package, so it stays a plain string.
__version__ = "0.2.0.dev0"

_getattr, __dir__, __all__ = attach(__name__, {
    "inference": ["load_model", "SuperResolver", "ModelSpec"],
    "image": ["Image"],
    "image.euclid": ["read_euclid_cutouts"],
    "instrument": ["Band", "Instrument", "EUCLID"],
    "psf": ["PSF", "PSFSet"],
    "psf.model": ["PSFModel", "as_psf_model"],
    "forward": ["ForwardModel", "EuclidForwardModel", "Observation", "noise", "artifacts"],
    "sky.generation.sersic_scenes": ["SersicScenes"],
    "training.recipe": ["TrainingRecipe"],
    "training.api": ["train"],
    "training.data": ["ArrayPairs", "RecordPairs", "SimulatedPairs"],
    "settings": ["Settings", "get_settings", "settings_context"],
    "config": ["Config"],
})


def __getattr__(name: str) -> Any:
    """A public name, imported on first use. ``Config`` warns at every use and is not kept on the package."""
    if name == "Config":
        # ``from euclid_polish import Config`` asks twice: hasattr() in the import system, then the import
        # itself. Only the second ask warns, so the statement warns once. The check relies on CPython, whose
        # _handle_fromlist in importlib._bootstrap makes the first ask; elsewhere the statement warns twice.
        if sys._getframe(1).f_globals.get("__name__") == "importlib._bootstrap":
            return import_module("euclid_polish.config").Config
        warnings.warn("euclid_polish.Config is deprecated: use euclid_polish.get_settings() for folders and "
                      "switches of this machine, and the settings that each class takes for science values",
                      DeprecationWarning, stacklevel=2)
        return import_module("euclid_polish.config").Config
    return _getattr(name)
