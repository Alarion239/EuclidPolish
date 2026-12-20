"""What every forward model has in common: one scene in, one :class:`Observation` out."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from euclid_polish.image import Image
from euclid_polish.image.units import electron_array
from euclid_polish.instrument import GRID_SCALE_RTOL, Instrument


@dataclass(frozen=True)
class Observation:
    """One simulated exposure stack and the sky behind it.

    Parameters
    ----------
    lr : Image
        What the telescope delivers, shape ``(H, W, C)`` in electrons on the LR grid. Pixels without data
        are exactly 0.
    truth : Image
        The scene with its stars, shape ``(rebin * H, rebin * W, C)`` in electrons on the HR grid. It has
        neither PSF nor noise. Rows and columns that do not fill an LR pixel are trimmed.
    """

    lr: Image
    truth: Image


class ObservationModel(ABC):
    """Anything that turns a clean scene into an observation of it.

    Attributes
    ----------
    instrument : Instrument
        The bands in channel order, and the LR and HR grids.
    """

    instrument: Instrument

    @abstractmethod
    def observe(
        self,
        scene: Image,
        *,
        stars: np.ndarray | None = None,
        rng: int | np.random.Generator | None = None,
    ) -> Observation:
        """Observe one scene.

        Parameters
        ----------
        scene : Image
            Clean sky, shape ``(H, W, C)`` in stack electrons on the HR grid, bands in the order of
            :attr:`instrument`.
        stars : ndarray, optional
            Electrons of the point sources, shape ``(H, W, C)`` on the same grid, with each star in one
            pixel. The model adds them to the scene. Giving them apart lets a model treat star cores and
            galaxy light differently.
        rng : int or numpy.random.Generator, optional
            Seed or generator. None draws a fresh seed.

        Returns
        -------
        Observation
        """


def check_scene(
    scene: Image, stars: np.ndarray | None, instrument: Instrument
) -> np.ndarray | None:
    """Check that a scene and its star plane fit an instrument.

    Parameters
    ----------
    scene : Image
        Clean sky on the HR grid, shape ``(H, W, C)``.
    stars : ndarray or None
        Star plane of the same shape, in electrons.
    instrument : Instrument
        The bands and the grids the scene must match.

    Returns
    -------
    ndarray or None
        The star plane as float32.

    Raises
    ------
    TypeError
        If ``scene`` is not an Image.
    ValueError
        If the bands, the pixel scale or the shape of the star plane are wrong, the scene is smaller than
        one LR pixel, or a pixel of either is not finite.
    """
    if not isinstance(scene, Image):
        raise TypeError(
            f"scene must be an Image, got {type(scene).__name__}; wrap an array with "
            f"Image(data, pixel_scale_arcsec={instrument.hr_scale_arcsec:g}, "
            f"band_names={instrument.band_names}, is_clean=True)")
    if tuple(scene.band_names) != instrument.band_names:
        raise ValueError(
            f"the scene has bands {tuple(scene.band_names)}, but {instrument.name} needs "
            f"{instrument.band_names} in this order")
    if not math.isclose(scene.pixel_scale_arcsec, instrument.hr_scale_arcsec, rel_tol=GRID_SCALE_RTOL):
        raise ValueError(
            f"the scene has {scene.pixel_scale_arcsec:g} arcsec per pixel, but the HR grid of "
            f"{instrument.name} has {instrument.hr_scale_arcsec:g}")
    if min(scene.spatial_shape) < instrument.rebin:
        raise ValueError(f"the scene has {scene.spatial_shape} pixels, less than one LR pixel of "
                         f"{instrument.rebin} x {instrument.rebin}")
    _check_finite("the scene", scene.data)
    if stars is None:
        return None
    plane = np.asarray(electron_array(stars, what="stars"), np.float32)
    if plane.shape != scene.data.shape:
        raise ValueError(f"stars has shape {plane.shape}, but the scene has {scene.data.shape}")
    _check_finite("stars", plane)
    return plane


def _check_finite(name: str, pixels: np.ndarray) -> None:
    # One bad pixel would spread over the whole band in the convolution.
    bad = int(pixels.size - np.count_nonzero(np.isfinite(pixels)))
    if bad:
        raise ValueError(f"{name} has {bad} pixels that are not finite; replace them first")
