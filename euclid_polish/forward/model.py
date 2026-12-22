"""A forward model built from parts, for any instrument."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from euclid_polish.forward.base import Observation, ObservationModel, check_scene
from euclid_polish.image import Image, Role
from euclid_polish.instrument import EUCLID, Instrument
from euclid_polish.psf.model import as_psf_model, on_hr_grid
from euclid_polish.sky.observation.kernel_choices import check_lr_pixels
from euclid_polish.sky.observation.optics import PixelReading, convolve_stars
from euclid_polish.sky.observation.parts import (
    Artifact,
    NoiseModel,
    apply_artifacts,
    apply_noise,
    check_artifacts,
    check_noise,
)


class ForwardModel(ObservationModel):
    """What an instrument delivers of a clean scene, with parts of your choice.

    The order is fixed: draw the PSF, convolve, turn HR pixels into LR pixels, add noise, then apply the
    artifacts in list order. PSF, noise and artifacts have their own random streams, so with the same seed
    a change to one leaves the draws of the others as they were.

    Parameters
    ----------
    psf : dict, PSF, PSFSet, path, callable or PSFModel
        Anything :func:`~euclid_polish.psf.as_psf_model` takes, usually a dict with one PSF per band.
    noise : NoiseModel, optional
        See :mod:`euclid_polish.forward.noise`. None means no noise.
    artifacts : sequence of Artifact, optional
        See :mod:`euclid_polish.forward.artifacts`.
    instrument : Instrument, optional
        The bands and the two grids.
    lr_pixels : {"sum", "center"}, optional
        ``"sum"`` adds the HR pixels inside every LR pixel. ``"center"`` reads the convolved scene at the LR
        pixel centers, for PSFs that already contain the LR pixel, such as those measured on LR images. A
        Gaussian is summed either way.

    Examples
    --------
    >>> from euclid_polish.forward import noise
    >>> from euclid_polish.instrument import Band, Instrument
    >>> from euclid_polish.psf import PSF
    >>> camera = Instrument(
    ...     name="MyCam", lr_scale_arcsec=0.2, hr_scale_arcsec=0.1,
    ...     bands=(Band.simple("r", 0.2, psf_fwhm_arcsec=0.7, zeropoint_ab=28.1, exposure_time_s=300.0),))
    >>> forward = ForwardModel(
    ...     {"r": PSF.gaussian(0.7, 0.1)}, noise.GaussianNoise(sigma_e=5.0), instrument=camera)
    >>> sky = Image(np.zeros((64, 64, 1), np.float32), 0.1, ("r",), is_clean=True)
    >>> forward.observe(sky, rng=1).lr
    Image(32x32, bands=r, 0.2 arcsec/px, role=lr)
    """

    def __init__(
        self,
        psf: Any,
        noise: NoiseModel | None = None,
        artifacts: Sequence[Artifact] = (),
        instrument: Instrument = EUCLID,
        lr_pixels: str = "sum",
    ) -> None:
        self.instrument = instrument
        self.lr_pixels = check_lr_pixels(lr_pixels)
        self.psf = as_psf_model(psf, instrument)
        self.noise = None if noise is None else check_noise(noise)
        self.artifacts = check_artifacts(artifacts)

    def __repr__(self) -> str:
        pixels = "" if self.lr_pixels == "sum" else f", lr_pixels={self.lr_pixels!r}"
        return (f"ForwardModel(psf={self.psf!r}, noise={self.noise!r}, artifacts={list(self.artifacts)!r}, "
                f"instrument={self.instrument.name!r}{pixels})")

    def observe(
        self,
        scene: Image,
        *,
        stars: np.ndarray | None = None,
        rng: int | np.random.Generator | None = None,
    ) -> Observation:
        """Observe one scene. See :meth:`ObservationModel.observe`.

        Raises
        ------
        ValueError
            If the bands, the pixel scale or the shape do not fit, or a pixel is not finite.
        """
        stars = check_scene(scene, stars, self.instrument)
        psf_rng, noise_rng, artifact_rng = np.random.default_rng(rng).spawn(3)
        rebin = self.instrument.rebin
        height, width = (n // rebin * rebin for n in scene.spatial_shape)
        sky = np.asarray(scene.data[:height, :width], np.float32)
        points = None if stars is None else stars[:height, :width]

        signal = self._observe_optics(sky, points, self.psf.sample(psf_rng))
        lr = signal.copy()
        if self.noise is not None:
            lr_shape = (signal.shape[0], signal.shape[1])
            state = self.noise.draw(lr_shape, self.instrument, noise_rng)
            for k, band in enumerate(self.instrument.bands):
                lr[..., k] = apply_noise(self.noise, signal[..., k], band, state, noise_rng)
        lr = apply_artifacts(lr, signal, self.artifacts, self.instrument, artifact_rng)

        wcs = scene.fits_wcs
        return Observation(
            lr=Image(
                lr, self.instrument.lr_scale_arcsec, self.instrument.band_names, is_clean=False, role=Role.LR,
                fits_wcs=None if wcs is None else wcs.scaled(1.0 / rebin),
                index=scene.index, subset=scene.subset),
            truth=Image(
                sky.copy() if points is None else sky + points, self.instrument.hr_scale_arcsec,
                self.instrument.band_names, is_clean=True, role=Role.HR, fits_wcs=wcs,
                index=scene.index, subset=scene.subset, metadata=scene.metadata),
        )

    def _observe_optics(self, sky: np.ndarray, stars: np.ndarray | None, psf_sample: Any) -> np.ndarray:
        """The noiseless observation, shape ``(h, w, C)`` in electrons per LR pixel."""
        planes = []
        for k, name in enumerate(self.instrument.band_names):
            psf = on_hr_grid(self.psf.kernel(name, psf_sample), self.instrument, name)
            reading = PixelReading.of(self.lr_pixels, psf, self.instrument.rebin)
            light = psf.convolved_with(reading.padded(sky[..., k]))
            if stars is not None:
                light = light + convolve_stars(stars[..., k], psf, margin=reading.margin)
            planes.append(reading.read(light))
        return np.stack(planes, axis=-1).astype(np.float32, copy=False)
