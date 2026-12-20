"""Live forward model for training: a clean field in, dirty crops out, new on every visit.

Records hold one realization of PSF, noise and artifacts per field. :class:`OnTheFlyForward` instead runs
the whole forward model on every visit of a clean field and cuts aligned LR and HR crops from the result.

* The model runs on the whole field, never on a padded crop. A bright star outside a crop scatters light of
  its PSF wings into it; a benchmark of crop-local convolution lost up to 50 to 84% of the read noise that
  way.
* One field is expensive and a crop is not, so every visit gives several crops. They share the PSF draw and
  the noise, as parts of one exposure do. The shuffle of the input pipeline spreads them over the batches.

The PSFs come from :func:`member_psf_sets`: a seeded random subset of the rotated kernel pools, different
for each member of an ensemble.

tf.data calls :meth:`OnTheFlyForward.crops` from several threads. Each call takes its own child of one
``SeedSequence`` under a lock; the heavy work runs without it.
"""

from __future__ import annotations

import inspect
import os
import threading
from typing import Any

import numpy as np

from euclid_polish.config import Config
from euclid_polish.forward.euclid import EuclidForwardModel
from euclid_polish.image import Image
from euclid_polish.psf.psf_library import (
    PSF_FALLBACK_ENV,
    load_all_band_psf_sets,
    psf_fallback_allowed,
)
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.psf.rotpool import load_all_band_rotpools, rotpool_path
from euclid_polish.sky.generation.sky_simulator import inject_bright_stars, inject_random_stars
from euclid_polish.sky.generation.stellar_sed import (
    EmpiricalStellarPrior,
    stellar_prior_density_arcmin2,
)
from euclid_polish.sky.observation import nisp_artefacts
from euclid_polish.sky.observation.bright_star_recipe import parse_bright_star_recipe
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)
from euclid_polish.sky.observation.off_field_stars import load_off_field_prior
from euclid_polish.training.settings import SceneSettings
from euclid_polish.training.smooth_light import field_colour, smooth_light
from euclid_polish.training.target_blur import (
    blur_target_array,
    validate_target_fwhm_arcsec,
)

#: Source clusters per member when a rotation pool is available. The bound
#: keeps a member from loading the whole pool of several GB.
DEFAULT_PSF_SUBSET = 64

#: Crops per visit, and their HR side. 256 is about half a field of 510 pixels
#: and a whole number of LR pixels; 255 is not.
DEFAULT_CROPS_PER_FIELD = SceneSettings.crops_per_field
DEFAULT_ONTHEFLY_HR_CROP_SIZE = SceneSettings.hr_crop_size


def validate_galaxy_blur(prob: float, fwhm_max_arcsec: float) -> tuple[float, float]:
    """Validate the galaxy pre-blur knobs: ``prob`` in [0, 1], the FWHM cap
    in (0, Config.TARGET_PSF_FWHM_MAX_ARCSEC] arcsec."""
    p, fwhm = float(prob), float(fwhm_max_arcsec)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"galaxy_blur_prob must be in [0, 1], got {prob!r}")
    if not 0.0 < fwhm <= Config.TARGET_PSF_FWHM_MAX_ARCSEC:
        raise ValueError("galaxy_blur_fwhm_max must be in (0, "
                         f"{Config.TARGET_PSF_FWHM_MAX_ARCSEC:g}] arcsec, got {fwhm_max_arcsec!r}")
    return p, fwhm


def validate_galaxy_flux_scale(prob: float) -> float:
    """Validate the galaxy flux-scale probability (in [0, 1])."""
    p = float(prob)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"galaxy_flux_scale_prob must be in [0, 1], got {prob!r}")
    return p


def validate_smooth_light(prob: float) -> float:
    """``smooth_light_prob`` as a float in [0, 1]."""
    prob = float(prob)
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"smooth_light_prob must be in [0, 1], got {prob!r}")
    return prob


def bright_star_kwargs(recipe: str | None) -> dict:
    """:class:`OnTheFlyForward` keyword arguments of a ``bright_stars``
    recipe (``sky.observation.bright_star_recipe.parse_bright_star_recipe``), the
    in-field cap defaulting to ``Config.TRAIN_INFIELD_BRIGHT_MAG_MIN``."""
    kw = parse_bright_star_recipe(recipe)
    if kw["infield_bright_mag_min"] is None:
        kw["infield_bright_mag_min"] = Config.TRAIN_INFIELD_BRIGHT_MAG_MIN
    return kw


def member_psf_sets(*, seed: int | None, psf_subset: int | None = None,
                    psf_dir: str = Config.EUCLID_PSF_DIR,
                    ) -> tuple[dict[str, PSFSet], str]:
    """The PSF sets a member's live forward model draws from.

    Parameters
    ----------
    seed : int or None
        Training seed of the member. It picks the subset, so the subset is reproducible and differs
        between members.
    psf_subset : int, optional
        Number of source clusters to take. Default :data:`DEFAULT_PSF_SUBSET`.
    psf_dir : str, optional
        Folder of the PSF files.

    Returns
    -------
    sets : dict of str to PSFSet
        The rotated kernels of the chosen clusters, by band.
    note : str
        What was chosen, for the training log.

    Raises
    ------
    FileNotFoundError
        If there is no rotation pool. Unrotated clusters change the recipe, so they are only used with
        ``EUCLID_POLISH_ALLOW_PSF_FALLBACK=1``.
    """
    subset = int(psf_subset) if psf_subset else DEFAULT_PSF_SUBSET
    pools = load_all_band_rotpools(psf_dir=psf_dir, subset_clusters=subset,
                                   subset_seed=seed)
    if pools is not None:
        n = pools[Config.BAND_VIS.name].n
        return pools, (f"pre-rotated pool, bagged to {subset} clusters "
                       f"({n} kernels/band, seed={seed})")
    if not psf_fallback_allowed():
        missing = [rotpool_path(band, psf_dir) for band in Config.BANDS
                   if not os.path.isfile(rotpool_path(band, psf_dir))]
        raise FileNotFoundError(
            f"no rotation pool for {len(missing)} band(s): {', '.join(missing)}. "
            "Build them with scripts/pregenerate_psf_rotations.py (seed 0, "
            f"12 rolls reproduces the production pools); {PSF_FALLBACK_ENV}=1 "
            "allows training on the unrotated cluster sets.")
    sets = load_all_band_psf_sets(psf_dir=psf_dir,
                                  target_pixel_scale=Config.DEFAULT_PIXEL_SCALE)
    return sets, ("no rotation pool on disk — full unrotated cluster sets "
                  "(build one with scripts/pregenerate_psf_rotations.py "
                  "for roll diversity + PSF bagging)")


#: The keywords of :class:`OnTheFlyForward` that describe the observation. An
#: injected simulator has its own settings for them.
_OBSERVATION_KEYWORDS = (
    "add_noise", "add_artifacts", "add_saturation", "pixel_scale_arcsec",
    "psf_warp_prob", "psf_warp_alpha_max", "psf_warp_sigma", "saturation_mask_prob",
    "noise_texture_jitter", "blank_pixels", "bright_star_far_field", "nisp_psf_taper",
    "off_field_stars", "bright_star_trails",
)


class OnTheFlyForward:
    """Turn clean fields into pairs of training crops, with new randomness on every call.

    A visit changes the galaxies, adds a new set of stars, observes the field and cuts crops. Every change
    of the scene draws random numbers only when it is on.

    Parameters
    ----------
    psf_sets : dict of str to PSFSet, optional
        Kernels of every band, for example from :func:`member_psf_sets`. One is drawn per visit and never
        rotated here, because the pools hold rotated kernels. Not with ``simulator``.
    seed : int, optional
        Fixes the sequence of visits.
    crops_per_field : int, optional
        Number ``K`` of crops per visit.
    hr_crop_size : int, optional
        Side ``c`` of a crop in HR pixels, a multiple of ``scale``.
    scale : int, optional
        HR pixels per LR pixel. It is fixed by the grids of the simulator, 2 for Euclid.
    add_noise, add_artifacts, add_saturation : bool, optional
        Stages of the observation.
    starless : bool, optional
        Leave the injected stars out of the target. The observation has them either way.
    inject_stars : bool, optional
        Add stars at all.
    star_density_arcmin2 : float, optional
        Stars per square arcmin. Default: the density of the prior, which is the one that generation used
        for the stars of the validation and test fields.
    star_prior_payload : dict, optional
        Magnitude law and colors of the stars. Needed when stars are injected.
    pixel_scale_arcsec : float, optional
        HR pixel scale of the fields.
    psf_warp_prob, psf_warp_alpha_max, psf_warp_sigma, saturation_mask_prob : float, optional
        See :class:`~euclid_polish.sky.observation.observation_simulator.ObservationSimulatorConfig`.
    target_fwhm_arcsec : float, optional
        FWHM of the Gaussian the target is blurred with.
    noise_texture_jitter : bool, optional
        Draw the number of exposures and the white share of the noise per scene and band, in the ranges of
        ``Config.NOISE_TEXTURE_JITTER_*``, so that no single texture can be learned.
    galaxy_blur_prob, galaxy_blur_fwhm_max_arcsec : float, optional
        Share of the visits with smoothed galaxies, and the largest FWHM.
    galaxy_flux_scale_prob : float, optional
        Share of the visits with the galaxies multiplied by a factor from
        ``Config.TRAIN_GALAXY_FLUX_SCALE_RANGE``, for bright extended cores.
    smooth_light_prob : float, optional
        Share of the visits with a piece of one large smooth galaxy added, see
        :mod:`euclid_polish.training.smooth_light`.
    nisp_artefacts_mode : {"off", "mask", "real"}, optional
        ``"real"`` pastes single-band artifacts cut from DR1 mosaics into the observation and then masks
        them as the viewer does; ``"mask"`` only masks. The network then trains on what the viewer gives it.
    blank_pixels : str or None, optional
        Release of the blank pixels. None or ``"off"`` gives the rectangular saturation blackout.
    bright_star_far_field, nisp_psf_taper, off_field_stars, bright_star_trails : bool, optional
        Pieces of the bright-star recipe. Trails need ``blank_pixels`` and are off without them.
    infield_bright_stars : bool, optional
        Add stars brighter than the stellar law at the counts of DR1.
    infield_bright_mag_min : float, optional
        VIS magnitude of the brightest of these.
    simulator : ObservationSimulator or EuclidForwardModel, optional
        Observe with this instead of a simulator made from ``psf_sets`` and the keywords. The keywords that
        describe the observation must then be left alone.

    Raises
    ------
    ValueError
        If a value is out of range, ``scale`` does not fit the grids, stars are asked for without a prior,
        or both ``simulator`` and settings of the observation are given.
    """

    def __init__(
        self,
        psf_sets: dict[str, PSFSet] | None = None,
        *,
        seed: int | None = None,
        crops_per_field: int = DEFAULT_CROPS_PER_FIELD,
        hr_crop_size: int = DEFAULT_ONTHEFLY_HR_CROP_SIZE,
        scale: int = Config.DEFAULT_REBIN_FACTOR,
        add_noise: bool = True,
        add_artifacts: bool = True,
        add_saturation: bool = True,
        starless: bool = False,
        inject_stars: bool = True,
        star_density_arcmin2: float | None = None,
        star_prior_payload: dict | None = None,
        pixel_scale_arcsec: float = Config.DEFAULT_PIXEL_SCALE,
        psf_warp_prob: float = Config.TRAIN_PSF_WARP_PROB,
        psf_warp_alpha_max: float = Config.TRAIN_PSF_WARP_ALPHA_MAX,
        psf_warp_sigma: float = Config.TRAIN_PSF_WARP_SIGMA,
        saturation_mask_prob: float = Config.TRAIN_SATURATION_MASK_PROB,
        target_fwhm_arcsec: float = Config.TARGET_PSF_FWHM_ARCSEC,
        noise_texture_jitter: bool = False,
        galaxy_blur_prob: float = Config.TRAIN_GALAXY_BLUR_PROB,
        galaxy_blur_fwhm_max_arcsec: float = Config.TRAIN_GALAXY_BLUR_FWHM_MAX_ARCSEC,
        galaxy_flux_scale_prob: float = Config.TRAIN_GALAXY_FLUX_SCALE_PROB,
        smooth_light_prob: float = Config.TRAIN_SMOOTH_LIGHT_PROB,
        nisp_artefacts_mode: str = Config.TRAIN_NISP_ARTEFACTS,
        blank_pixels: str | None = Config.TRAIN_BLANK_PIXELS,
        bright_star_far_field: bool = Config.TRAIN_BRIGHT_STAR_FAR_FIELD,
        nisp_psf_taper: bool = Config.TRAIN_NISP_PSF_TAPER,
        off_field_stars: bool = Config.TRAIN_OFF_FIELD_STARS,
        infield_bright_stars: bool = Config.TRAIN_INFIELD_BRIGHT_STARS,
        infield_bright_mag_min: float = Config.TRAIN_INFIELD_BRIGHT_MAG_MIN,
        bright_star_trails: bool = Config.TRAIN_BRIGHT_STAR_TRAILS,
        simulator: ObservationSimulator | EuclidForwardModel | None = None,
    ) -> None:
        if simulator is None:
            if psf_sets is None:
                raise ValueError("give psf_sets, a PSFSet for every band, or a simulator")
            if not 0.0 <= float(saturation_mask_prob) <= Config.TRAIN_SATURATION_MASK_PROB_MAX:
                raise ValueError(
                    "saturation_mask_prob must be in [0, "
                    f"{Config.TRAIN_SATURATION_MASK_PROB_MAX:g}] for training"
                )
            release = str(blank_pixels) if blank_pixels and blank_pixels != "off" else None
            self._sim = ObservationSimulator(
                psf_sets_by_band=psf_sets,
                config=ObservationSimulatorConfig(
                    hr_pixel_scale=float(pixel_scale_arcsec),
                    add_noise=add_noise, add_artifacts=add_artifacts,
                    add_saturation=add_saturation,
                    psf_warp_prob=float(psf_warp_prob),
                    psf_warp_alpha_max=float(psf_warp_alpha_max),
                    psf_warp_sigma=float(psf_warp_sigma),
                    saturation_mask_prob=float(saturation_mask_prob),
                    noise_texture_exposures=(
                        Config.NOISE_TEXTURE_JITTER_EXPOSURES if noise_texture_jitter else None),
                    noise_texture_white_max=(
                        float(Config.NOISE_TEXTURE_JITTER_WHITE_MAX) if noise_texture_jitter else 0.0),
                    blank_pixels=release,
                    bright_star_far_field=bool(bright_star_far_field),
                    nisp_psf_taper=bool(nisp_psf_taper),
                    off_field_stars=bool(off_field_stars),
                    bright_star_trails=bool(bright_star_trails) and release is not None,
                ))
        else:
            given = locals()
            _refuse_observation_settings({name: given[name] for name in _OBSERVATION_KEYWORDS}, psf_sets)
            self._sim = _unwrapped(simulator)
        config = self._sim.config
        self.blank_pixels = config.blank_pixels
        self.noise_texture_jitter = config.noise_texture_exposures is not None
        self.pixel_scale_arcsec = float(config.hr_pixel_scale)
        self.scale = int(scale)
        instrument = self._sim.instrument
        if self.scale != instrument.rebin:
            raise ValueError(
                f"scale must be {instrument.rebin}, got {scale}: the observation sums "
                f"{instrument.rebin} x {instrument.rebin} pixels of {instrument.hr_scale_arcsec:g} arcsec "
                f"into one of {instrument.lr_scale_arcsec:g} arcsec")
        self.crops_per_field = int(crops_per_field)
        if self.crops_per_field < 1:
            raise ValueError(f"crops_per_field must be at least 1, got {crops_per_field}")
        self.hr_crop_size = int(hr_crop_size)
        if self.hr_crop_size < self.scale or self.hr_crop_size % self.scale:
            raise ValueError(
                f"hr_crop_size must be a positive multiple of the scale {self.scale}, got {hr_crop_size}")
        self.target_fwhm_arcsec = validate_target_fwhm_arcsec(target_fwhm_arcsec)

        # Changes of the galaxies, before the stars are drawn.
        self.galaxy_blur_prob, self.galaxy_blur_fwhm_max_arcsec = validate_galaxy_blur(
            galaxy_blur_prob, galaxy_blur_fwhm_max_arcsec)
        self.galaxy_flux_scale_prob = validate_galaxy_flux_scale(galaxy_flux_scale_prob)
        self.smooth_light_prob = validate_smooth_light(smooth_light_prob)
        self.nisp_artefacts = nisp_artefacts.validate_mode(nisp_artefacts_mode)
        self._artefact_library = (nisp_artefacts.load_library()
                                  if self.nisp_artefacts == "real" else None)

        # Stars. ``starless`` only picks the target.
        self.starless = bool(starless)
        self.infield_bright_stars = bool(infield_bright_stars)
        self.infield_bright_mag_min = float(infield_bright_mag_min)
        self._bright_prior = load_off_field_prior() if self.infield_bright_stars else None
        self.inject_stars = bool(inject_stars)
        self.stellar_prior = (
            EmpiricalStellarPrior.from_payload(star_prior_payload)
            if star_prior_payload else None
        )
        if star_density_arcmin2 is None:
            star_density_arcmin2 = (
                stellar_prior_density_arcmin2(star_prior_payload)
                if star_prior_payload else Config.DEFAULT_STAR_DENSITY_ARCMIN2
            )
        self.star_density_arcmin2 = float(star_density_arcmin2)
        if (
            self.inject_stars
            and self.star_density_arcmin2 > 0.0
            and self.stellar_prior is None
        ):
            raise ValueError(
                "star injection requires an active empirical stellar prior"
            )
        self._seq = np.random.SeedSequence(seed)
        # SeedSequence.spawn is not thread-safe.
        self._seq_lock = threading.Lock()

    def _rng(self) -> np.random.Generator:
        with self._seq_lock:
            child = self._seq.spawn(1)[0]
        return np.random.default_rng(child)

    def _inject_stars(self, canvas: np.ndarray, rng: np.random.Generator) -> None:
        """Deposit a fresh random star realization onto ``canvas`` in place."""
        if not self.inject_stars or self.star_density_arcmin2 <= 0.0:
            return
        side_arcmin = canvas.shape[0] * self.pixel_scale_arcsec / 60.0
        n_stars = int(rng.poisson(self.star_density_arcmin2 * side_arcmin ** 2))
        assert self.stellar_prior is not None
        inject_random_stars(
            canvas, rng, n_stars=n_stars,
            stellar_prior=self.stellar_prior)
        if self._bright_prior is not None:
            inject_bright_stars(
                canvas, rng, prior=self._bright_prior, stellar_prior=self.stellar_prior,
                mag_min=self.infield_bright_mag_min,
                pixel_scale_arcsec=self.pixel_scale_arcsec)

    def _blur_galaxies(self, field: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """The field, smoothed on a ``galaxy_blur_prob`` share of the visits.

        One Gaussian for all bands, with a FWHM uniform up to the maximum. It conserves flux. The stars
        are drawn later and stay sharp.
        """
        if self.galaxy_blur_prob <= 0.0 or rng.random() >= self.galaxy_blur_prob:
            return field
        fwhm = float(rng.uniform(0.0, self.galaxy_blur_fwhm_max_arcsec))
        return blur_target_array(field, fwhm, pixel_scale_arcsec=self.pixel_scale_arcsec)

    def _scale_galaxies(self, field: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """The field, multiplied by one log-uniform factor on a ``galaxy_flux_scale_prob`` share of the
        visits. The stars are drawn later and keep their calibrated magnitudes."""
        if self.galaxy_flux_scale_prob <= 0.0 or rng.random() >= self.galaxy_flux_scale_prob:
            return field
        lo, hi = Config.TRAIN_GALAXY_FLUX_SCALE_RANGE
        s = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        return (field * np.float32(s)).astype(np.float32, copy=False)

    def _add_smooth_light(self, field: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """The field plus a piece of one large smooth galaxy with the colors of the scene, on a
        ``smooth_light_prob`` share of the visits."""
        if self.smooth_light_prob <= 0.0 or rng.random() >= self.smooth_light_prob:
            return field
        extra = smooth_light(field.shape[:2], rng, pixel_scale_arcsec=self.pixel_scale_arcsec,
                             scale=self.scale, colour=field_colour(field))
        return (field + extra).astype(np.float32, copy=False)

    def _nisp_artefacts(self, lr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """The observation with single-band NISP artifacts pasted in and masked, as the mode says.

        Only ``"real"`` draws random numbers.
        """
        if self.nisp_artefacts == "off":
            return lr
        if self._artefact_library is not None:
            lr = self._artefact_library.inject(lr, rng)
        return nisp_artefacts.mask_field(lr)[0]

    def crops(self, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Observe one field and cut aligned crops.

        Parameters
        ----------
        field : ndarray, shape (H, W, 4), electrons per HR pixel
            Clean galaxies, without stars.

        Returns
        -------
        lr : ndarray, shape (K, c / scale, c / scale, 4), float32, electrons per LR pixel
            The observation.
        hr : ndarray, shape (K, c, c, 4), float32, electrons per HR pixel
            The target. LR pixel ``(i, j)`` covers HR pixels ``(scale * i, scale * j)`` and up.
        """
        field = np.asarray(field, np.float32)
        band_names = self._sim.instrument.band_names
        if field.ndim != 3 or field.shape[-1] != len(band_names):
            raise ValueError(f"expected (H, W, {len(band_names)}) clean field, got {field.shape}")
        c, s = self.hr_crop_size, self.scale
        if field.shape[0] < c or field.shape[1] < c:
            raise ValueError(
                f"field {field.shape[:2]} smaller than the HR crop {c}")
        rng = self._rng()
        field = self._blur_galaxies(field, rng)
        field = self._scale_galaxies(field, rng)
        field = self._add_smooth_light(field, rng)

        # The stars stay on their own plane: the target may leave them out,
        # and saturation treats them differently from galaxy light.
        stars = np.zeros_like(field)
        self._inject_stars(stars, rng)
        scene = Image(data=field, pixel_scale_arcsec=self.pixel_scale_arcsec,
                      band_names=band_names, is_clean=True)
        observed, truth = self._sim.process(scene, rng, star_hr_4ch=stars)
        lr = self._nisp_artefacts(np.asarray(observed.data, np.float32), rng)
        height, width = truth.spatial_shape
        target = field[:height, :width, :] if self.starless else np.asarray(truth.data, np.float32)
        # Blurring before the crops are cut keeps their borders free of edge effects.
        hr = blur_target_array(
            target, self.target_fwhm_arcsec,
            pixel_scale_arcsec=self.pixel_scale_arcsec,
        )

        lr_crops = np.empty((self.crops_per_field, c // s, c // s, lr.shape[-1]),
                            np.float32)
        hr_crops = np.empty((self.crops_per_field, c, c, hr.shape[-1]),
                            np.float32)
        max_x = (hr.shape[0] - c) // s * s
        max_y = (hr.shape[1] - c) // s * s
        for k in range(self.crops_per_field):
            # Whole LR pixels, as the crops from records.
            x = int(rng.integers(0, max_x + 1)) // s * s
            y = int(rng.integers(0, max_y + 1)) // s * s
            hr_crops[k] = hr[x: x + c, y: y + c, :]
            lr_crops[k] = lr[x // s: (x + c) // s, y // s: (y + c) // s, :]
        return lr_crops, hr_crops


def _unwrapped(simulator: ObservationSimulator | EuclidForwardModel) -> ObservationSimulator:
    if isinstance(simulator, EuclidForwardModel):
        return simulator.simulator
    if not isinstance(simulator, ObservationSimulator):
        raise TypeError("simulator must be an ObservationSimulator or an EuclidForwardModel, got "
                        f"{type(simulator).__name__}")
    return simulator


def _refuse_observation_settings(given: dict[str, Any], psf_sets: dict[str, PSFSet] | None) -> None:
    """Raise ValueError when settings that an injected simulator would ignore differ from their default."""
    defaults = inspect.signature(OnTheFlyForward.__init__).parameters
    ignored = [name for name, value in given.items() if value != defaults[name].default]
    if psf_sets is not None:
        ignored.insert(0, "psf_sets")
    if ignored:
        raise ValueError(f"the simulator has its own {', '.join(ignored)}; set them there")
