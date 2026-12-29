"""Live forward model for training: a clean field in, dirty crops out, new on every visit.

Records hold one realization of PSF, noise and artifacts per field. :class:`OnTheFlyForward` instead runs
the whole forward model on every visit of a clean field and cuts aligned LR and HR crops from the result.

* The model runs on the whole field, never on a padded crop. A bright star outside a crop scatters light of
  its PSF wings into it; a benchmark of crop-local convolution lost up to 50 to 84% of the read noise that
  way.
* One field is expensive and a crop is not, so every visit gives several crops. They share the PSF draw and
  the noise, as parts of one exposure do. The shuffle of the input pipeline spreads them over the batches.

The PSFs come from :func:`member_psf_sets`: a seeded random subset of the rotated kernel pools.

tf.data calls :meth:`OnTheFlyForward.crops` from several threads. Each call takes its own child of one
``SeedSequence`` under a lock; the heavy work runs without it.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from euclid_polish.forward.euclid import EuclidForwardModel
from euclid_polish.forward.recipes import RECIPES
from euclid_polish.forward.record_sets.description import INFIELD_SETTINGS
from euclid_polish.forward.record_sets.observation import describe_observation
from euclid_polish.image import Image
from euclid_polish.instrument import EUCLID
from euclid_polish.io.checksums import json_sha256
from euclid_polish.io.holdout import EVERY, part_of_split
from euclid_polish.psf.fingerprint import PSF_KERNELS, kernel_fingerprints
from euclid_polish.psf.psf_library import (
    PSF_FALLBACK_ENV,
    load_all_band_psf_sets,
    psf_fallback_allowed,
)
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.psf.rotpool import (
    clipped_pools,
    has_all_pools,
    load_all_band_rotpools,
    require_pool_wings,
    rotpool_path,
)
from euclid_polish.settings import get_settings
from euclid_polish.sky.generation.scene_stars import star_points
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig
from euclid_polish.sky.generation.sky_simulator import inject_bright_stars, inject_random_stars
from euclid_polish.sky.generation.stellar_sed import (
    EmpiricalStellarPrior,
    stellar_prior_density_arcmin2,
)
from euclid_polish.sky.observation import nisp_artefacts
from euclid_polish.sky.observation.bright_star_recipe import (
    TRAIN_INFIELD_BRIGHT_MAG_MIN,
    bright_star_kwargs,
)
from euclid_polish.sky.observation.noise import NoiseTextureJitter
from euclid_polish.sky.observation.observation_simulator import (
    ObservationSimulator,
    ObservationSimulatorConfig,
)
from euclid_polish.sky.observation.off_field_stars import load_off_field_prior
from euclid_polish.sky.observation.psf_wings import AS_MEASURED, psf_wing_laws
from euclid_polish.training.settings import (
    DEFAULT_PSF_SUBSET,
    TRAIN_GALAXY_FLUX_SCALE_RANGE,
    ObservationSettings,
    SceneSettings,
    check_setting,
)
from euclid_polish.training.smooth_light import field_colour, smooth_light
from euclid_polish.training.target_blur import (
    blur_target_array,
    check_star_blur,
    validate_target_fwhm_arcsec,
)


def require_usable_pools(psf_dir: str | os.PathLike[str] | None, *, psf_wings: str,
                         keep_negative_pixels: bool) -> None:
    """Raise the errors of :func:`member_psf_sets` about the rotation pools without reading a kernel."""
    psf_dir = get_settings().path("euclid_psf_dir") if psf_dir is None else psf_dir
    if has_all_pools(psf_dir):
        require_pool_wings(psf_dir, psf_wings)
        _refuse_clipped(clipped_pools(psf_dir), psf_dir, keep_negative_pixels)
    else:
        _require_fallback(psf_dir)


def member_psf_sets(*, seed: int | None, psf_subset: int | None = None,
                    psf_dir: str | os.PathLike[str] | None = None,
                    psf_wings: str = AS_MEASURED, keep_negative_pixels: bool = False,
                    test_sources: str = ObservationSettings.test_sources) -> tuple[dict[str, PSFSet], str]:
    """The PSF sets a member's live forward model draws from.

    Parameters
    ----------
    seed : int or None
        Training seed of the member. It picks the subset, so the subset is reproducible and differs
        between members.
    psf_subset : int, optional
        Number of source clusters to take. Default :data:`DEFAULT_PSF_SUBSET`.
    psf_dir : str or path, optional
        Folder of the PSF files. Default: the folder ``euclid_psf_dir`` of the settings, read now.
    psf_wings : {"as_measured", "halo_matched"}, optional
        Wings the kernels must have, see :mod:`euclid_polish.sky.observation.psf_wings`. A pool has those it
        was built with.
    keep_negative_pixels : bool, optional
        The rolls of the kernels must have kept their negative pixels.
    test_sources : {"shared", "held_out"}, optional
        With ``"held_out"`` the clusters that :mod:`euclid_polish.io.holdout` keeps for the test are never
        chosen.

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
    ValueError
        If the pool was built with other wings, or clipped although ``keep_negative_pixels`` is set.
    """
    psf_dir = get_settings().path("euclid_psf_dir") if psf_dir is None else psf_dir
    subset = int(psf_subset) if psf_subset else DEFAULT_PSF_SUBSET
    part = part_of_split(test_sources, "train")
    without = "" if part == EVERY else ", without those of the test"
    pools = load_all_band_rotpools(psf_dir=psf_dir, subset_clusters=subset,
                                   subset_seed=seed, wings=psf_wings, part=part)
    if pools is not None:
        _refuse_clipped([name for name, kernels in pools.items() if not kernels.signed], psf_dir,
                        keep_negative_pixels)
        n = pools[EUCLID["VIS"].name].n
        return pools, (f"pre-rotated pool, bagged to {subset} clusters{without} "
                       f"({n} kernels/band, seed={seed})")
    _require_fallback(psf_dir)
    sets = load_all_band_psf_sets(psf_dir=psf_dir,
                                  target_pixel_scale=EUCLID.hr_scale_arcsec,
                                  wing_laws=psf_wing_laws(psf_wings))
    sets = {name: kernels.of_part(part) for name, kernels in sets.items()}
    if keep_negative_pixels:
        sets = {name: kernels.as_signed() for name, kernels in sets.items()}
    return sets, (f"no rotation pool on disk — full unrotated cluster sets{without} "
                  "(build one with scripts/pregenerate_psf_rotations.py "
                  "for roll diversity + PSF bagging)")


def _require_fallback(psf_dir: str | os.PathLike[str]) -> None:
    """Raise FileNotFoundError for missing pools, unless the unrotated clusters may take their place."""
    if psf_fallback_allowed():
        return
    missing = [rotpool_path(band, psf_dir) for band in EUCLID.bands
               if not os.path.isfile(rotpool_path(band, psf_dir))]
    raise FileNotFoundError(
        f"no rotation pool for {len(missing)} band(s): {', '.join(missing)}. "
        "Name their folder with --psf-dir (or the setting euclid_psf_dir), or "
        "build them with scripts/pregenerate_psf_rotations.py (seed 0, "
        f"12 rolls reproduces the production pools); {PSF_FALLBACK_ENV}=1 "
        "allows training on the unrotated cluster sets.")


def _refuse_clipped(clipped: list[str], psf_dir: str | os.PathLike[str], keep_negative_pixels: bool) -> None:
    """Raise ValueError if pools were ``clipped`` although the run keeps negative pixels."""
    if keep_negative_pixels and clipped:
        raise ValueError(
            f"the rotation pools in {psf_dir} were clipped when they were rolled ({', '.join(clipped)}), but "
            "the run keeps negative pixels. Name the folder of others with --psf-dir (or the setting "
            "euclid_psf_dir), or build them with scripts/pregenerate_psf_rotations.py "
            "--keep-negative-pixels --out-dir <folder>")


@dataclass(frozen=True, kw_only=True)
class _Observation:
    """The keywords of :class:`OnTheFlyForward` that describe the observation.

    An injected simulator has its own settings for them.
    """

    add_noise: bool = True
    add_artifacts: bool = True
    add_saturation: bool = True
    pixel_scale_arcsec: float = EUCLID.hr_scale_arcsec
    psf_warp_prob: float = ObservationSettings.psf_warp_prob
    psf_warp_alpha_max: float = ObservationSettings.psf_warp_alpha_max
    psf_warp_sigma: float = ObservationSettings.psf_warp_sigma
    saturation_mask_prob: float = ObservationSettings.saturation_mask_prob
    noise_texture_jitter: bool = ObservationSettings.noise_texture_jitter
    blank_pixels: str | None = ObservationSettings.blank_pixels
    lr_pixels: str = ObservationSettings.lr_pixels
    source_noise: str = ObservationSettings.source_noise
    defect_rates: str = ObservationSettings.defect_rates
    psf_warp_center: str = ObservationSettings.psf_warp_center
    psf_negative_pixels: str = ObservationSettings.psf_negative_pixels
    bright_star_far_field: bool = RECIPES["training"]["bright_star_far_field"]
    nisp_psf_taper: bool = RECIPES["training"]["nisp_psf_taper"]
    off_field_stars: bool = RECIPES["training"]["off_field_stars"]
    bright_star_trails: bool = RECIPES["training"]["bright_star_trails"]
    star_positions: str = ObservationSettings.star_positions

    def config(self) -> ObservationSimulatorConfig:
        """Return the settings of the simulator of this observation."""
        release = None if self.blank_pixels in (None, "", "off") else self.blank_pixels
        jitter = self.noise_texture_jitter
        return ObservationSimulatorConfig(
            hr_pixel_scale=self.pixel_scale_arcsec,
            add_noise=self.add_noise, add_artifacts=self.add_artifacts,
            add_saturation=self.add_saturation,
            psf_warp_prob=self.psf_warp_prob,
            psf_warp_alpha_max=self.psf_warp_alpha_max,
            psf_warp_sigma=self.psf_warp_sigma,
            saturation_mask_prob=check_setting("saturation_mask_prob", self.saturation_mask_prob),
            noise_texture_exposures=NoiseTextureJitter.exposures if jitter else None,
            noise_texture_white_max=NoiseTextureJitter.white_max if jitter else 0.0,
            blank_pixels=release,
            lr_pixels=self.lr_pixels, source_noise=self.source_noise, defect_rates=self.defect_rates,
            psf_warp_center=self.psf_warp_center, psf_negative_pixels=self.psf_negative_pixels,
            bright_star_far_field=self.bright_star_far_field,
            nisp_psf_taper=self.nisp_psf_taper,
            off_field_stars=self.off_field_stars,
            bright_star_trails=self.bright_star_trails and release is not None,
            star_positions=self.star_positions,
        )

    def simulator(self, psf_sets: dict[str, PSFSet]) -> ObservationSimulator:
        """Return the simulator of this observation."""
        clipped = [name for name, kernels in psf_sets.items() if not kernels.signed]
        if self.psf_negative_pixels == "keep" and clipped:
            raise ValueError(
                f"psf_negative_pixels='keep' needs kernels that were not clipped when they were rolled, and "
                f"those of {', '.join(clipped)} do not say so. Build the rotation pool with "
                "scripts/pregenerate_psf_rotations.py --keep-negative-pixels, or mark kernels of your own "
                "with PSFSet.as_signed()")
        return ObservationSimulator(psf_sets_by_band=psf_sets, config=self.config())

    def changed(self) -> list[str]:
        """Return the names of the keywords that are not at their default."""
        return [item.name for item in fields(self) if getattr(self, item.name) != item.default]


def observation_keywords(settings: ObservationSettings) -> dict[str, Any]:
    """Return the keywords of :class:`OnTheFlyForward` that say how training with these settings observes."""
    recipe = {**bright_star_kwargs(settings.bright_stars),
              "psf_negative_pixels": "keep" if settings.keeps_negative_pixels else "clip"}
    return {item.name: recipe[item.name] if item.name in recipe else getattr(settings, item.name)
            for item in fields(_Observation) if item.name in recipe or hasattr(settings, item.name)}


def live_observation(settings: ObservationSettings) -> ObservationSimulatorConfig:
    """Return the settings of the simulator of live training."""
    return _Observation(**observation_keywords(settings)).config()


def describe_live_observation(settings: ObservationSettings) -> dict[str, Any]:
    """Return the observation of live training as the description of a record file would say it."""
    return describe_observation(live_observation(settings), psf_wings=settings.psf_wings)


def live_infield_stars(settings: ObservationSettings) -> dict[str, Any]:
    """Return the bright stars that live training adds to the field, as a scene description names them."""
    recipe = bright_star_kwargs(settings.bright_stars)
    return {name: recipe[name] for name in INFIELD_SETTINGS}


def live_star_population(star_prior_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return the stars that live training draws, as a scene description names them."""
    return {"star_density_arcmin2": stellar_prior_density_arcmin2(dict(star_prior_payload)),
            "star_prior": json_sha256(star_prior_payload)}


def live_kernels(settings: ObservationSettings) -> dict[str, Any]:
    """Return what ``origin.json`` says about the measured kernels of a run that starts now.

    Empty without live observation, and if the pools do not say it or no band has measured kernels.
    """
    kernels = kernel_fingerprints(for_training=True) if settings.forward_onthefly else None
    return {PSF_KERNELS: kernels} if kernels else {}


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
        :class:`~euclid_polish.sky.observation.noise.NoiseTextureJitter`, so that no single texture can be
        learned.
    galaxy_blur_prob, galaxy_blur_fwhm_max_arcsec : float, optional
        Share of the visits with smoothed galaxies, and the largest FWHM.
    galaxy_flux_scale_prob : float, optional
        Share of the visits with the galaxies multiplied by a factor from
        :data:`~euclid_polish.training.settings.TRAIN_GALAXY_FLUX_SCALE_RANGE`, for bright extended cores.
    smooth_light_prob : float, optional
        Share of the visits with a piece of one large smooth galaxy added, see
        :mod:`euclid_polish.training.smooth_light`.
    nisp_artefacts_mode : {"off", "mask", "real", "pasted"}, optional
        ``"pasted"`` pastes single-band artifacts cut from DR1 mosaics into the observation. ``"real"`` does
        too and then masks them as the viewer does; ``"mask"`` only masks. With these two the network trains
        on what the viewer gives it.
    blank_pixels : str or None, optional
        Release of the blank pixels. None or ``"off"`` gives the rectangular saturation blackout.
    lr_pixels, source_noise, defect_rates, psf_warp_center, psf_negative_pixels : str, optional
        Corrections of the observation, off by default, see
        :class:`~euclid_polish.sky.observation.observation_simulator.ObservationSimulatorConfig`.
        ``psf_negative_pixels="keep"`` needs ``psf_sets`` whose rolls kept them.
    bright_star_far_field, nisp_psf_taper, off_field_stars, bright_star_trails : bool, optional
        Pieces of the bright-star recipe. Trails need ``blank_pixels`` and are off without them.
    infield_bright_stars : bool, optional
        Add stars brighter than the stellar law at the counts of DR1.
    infield_bright_mag_min : float, optional
        VIS magnitude of the brightest of these.
    star_positions : {"nearest_pixel", "exact"}, optional
        Whether a star keeps its position between the pixel centers, in the crops of both images. ``"exact"``
        needs the default ``target_fwhm_arcsec``, for which the star patches are made.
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
        crops_per_field: int = SceneSettings.crops_per_field,
        hr_crop_size: int = SceneSettings.hr_crop_size,
        scale: int = EUCLID.rebin,
        add_noise: bool = _Observation.add_noise,
        add_artifacts: bool = _Observation.add_artifacts,
        add_saturation: bool = _Observation.add_saturation,
        inject_stars: bool = True,
        star_density_arcmin2: float | None = None,
        star_prior_payload: dict | None = None,
        pixel_scale_arcsec: float = _Observation.pixel_scale_arcsec,
        psf_warp_prob: float = _Observation.psf_warp_prob,
        psf_warp_alpha_max: float = _Observation.psf_warp_alpha_max,
        psf_warp_sigma: float = _Observation.psf_warp_sigma,
        saturation_mask_prob: float = _Observation.saturation_mask_prob,
        target_fwhm_arcsec: float = SceneSettings.target_psf_fwhm_arcsec,
        noise_texture_jitter: bool = _Observation.noise_texture_jitter,
        galaxy_blur_prob: float = SceneSettings.galaxy_blur_prob,
        galaxy_blur_fwhm_max_arcsec: float = SceneSettings.galaxy_blur_fwhm_max,
        galaxy_flux_scale_prob: float = SceneSettings.galaxy_flux_scale_prob,
        smooth_light_prob: float = SceneSettings.smooth_light_prob,
        nisp_artefacts_mode: str = ObservationSettings.nisp_artefacts,
        blank_pixels: str | None = _Observation.blank_pixels,
        lr_pixels: str = _Observation.lr_pixels,
        source_noise: str = _Observation.source_noise,
        defect_rates: str = _Observation.defect_rates,
        psf_warp_center: str = _Observation.psf_warp_center,
        psf_negative_pixels: str = _Observation.psf_negative_pixels,
        bright_star_far_field: bool = _Observation.bright_star_far_field,
        nisp_psf_taper: bool = _Observation.nisp_psf_taper,
        off_field_stars: bool = _Observation.off_field_stars,
        infield_bright_stars: bool = False,
        infield_bright_mag_min: float = TRAIN_INFIELD_BRIGHT_MAG_MIN,
        bright_star_trails: bool = _Observation.bright_star_trails,
        star_positions: str = _Observation.star_positions,
        simulator: ObservationSimulator | EuclidForwardModel | None = None,
    ) -> None:
        observation = _Observation(
            add_noise=add_noise, add_artifacts=add_artifacts, add_saturation=add_saturation,
            pixel_scale_arcsec=pixel_scale_arcsec, psf_warp_prob=psf_warp_prob,
            psf_warp_alpha_max=psf_warp_alpha_max, psf_warp_sigma=psf_warp_sigma,
            saturation_mask_prob=saturation_mask_prob, noise_texture_jitter=noise_texture_jitter,
            blank_pixels=blank_pixels, lr_pixels=lr_pixels, source_noise=source_noise,
            defect_rates=defect_rates, psf_warp_center=psf_warp_center,
            psf_negative_pixels=psf_negative_pixels, bright_star_far_field=bright_star_far_field,
            nisp_psf_taper=nisp_psf_taper, off_field_stars=off_field_stars,
            bright_star_trails=bright_star_trails, star_positions=star_positions)
        self._sim = _simulator(observation, psf_sets, simulator)
        config = self._sim.config
        self.blank_pixels = config.blank_pixels
        self.noise_texture_jitter = config.noise_texture_exposures is not None
        self.pixel_scale_arcsec = float(config.hr_pixel_scale)
        self.scale = int(scale)
        self.crops_per_field = check_setting("crops_per_field", crops_per_field)
        self.hr_crop_size = int(hr_crop_size)
        self._check_grids()
        self.target_fwhm_arcsec = validate_target_fwhm_arcsec(target_fwhm_arcsec)
        self.star_positions = config.star_positions
        check_star_blur(self.star_positions, self.target_fwhm_arcsec)

        # Changes of the galaxies, before the stars are drawn.
        self.galaxy_blur_prob = check_setting("galaxy_blur_prob", galaxy_blur_prob)
        self.galaxy_blur_fwhm_max_arcsec = check_setting("galaxy_blur_fwhm_max", galaxy_blur_fwhm_max_arcsec)
        self.galaxy_flux_scale_prob = check_setting("galaxy_flux_scale_prob", galaxy_flux_scale_prob)
        self.smooth_light_prob = check_setting("smooth_light_prob", smooth_light_prob)
        self.nisp_artefacts = nisp_artefacts.validate_mode(nisp_artefacts_mode)
        self._artefact_library = (nisp_artefacts.load_library()
                                  if self.nisp_artefacts in nisp_artefacts.PASTING else None)

        self.infield_bright_stars = infield_bright_stars
        self.infield_bright_mag_min = float(infield_bright_mag_min)
        self._bright_prior = load_off_field_prior() if infield_bright_stars else None
        self.inject_stars = inject_stars
        self.stellar_prior = (EmpiricalStellarPrior.from_payload(star_prior_payload) if star_prior_payload
                              else None)
        if star_density_arcmin2 is None:
            star_density_arcmin2 = (stellar_prior_density_arcmin2(star_prior_payload) if star_prior_payload
                                    else SkySimulatorConfig.star_density_arcmin2)
        self.star_density_arcmin2 = float(star_density_arcmin2)
        if inject_stars and self.star_density_arcmin2 > 0.0 and self.stellar_prior is None:
            raise ValueError("star injection requires an active empirical stellar prior")
        self._seq = np.random.SeedSequence(seed)
        # SeedSequence.spawn is not thread-safe.
        self._seq_lock = threading.Lock()

    @property
    def keeps_negative_pixels(self) -> bool:
        """bool : Whether the kernels keep negative pixels when they are warped."""
        return self._sim.config.psf_negative_pixels == "keep"

    def _check_grids(self) -> None:
        """Raise ValueError unless the crops and the scale fit the pixel grids of the simulator."""
        instrument = self._sim.instrument
        if self.scale != instrument.rebin:
            raise ValueError(
                f"scale must be {instrument.rebin}, got {self.scale}: the observation sums "
                f"{instrument.rebin} x {instrument.rebin} pixels of {instrument.hr_scale_arcsec:g} arcsec "
                f"into one of {instrument.lr_scale_arcsec:g} arcsec")
        if self.hr_crop_size < self.scale or self.hr_crop_size % self.scale:
            raise ValueError(f"hr_crop_size must be a positive multiple of the scale {self.scale}, "
                             f"got {self.hr_crop_size}")

    def _rng(self) -> np.random.Generator:
        with self._seq_lock:
            child = self._seq.spawn(1)[0]
        return np.random.default_rng(child)

    def _inject_stars(self, canvas: np.ndarray, rng: np.random.Generator) -> list[dict[str, Any]]:
        """Deposit a fresh random star realization onto ``canvas`` in place and return its records."""
        if not self.inject_stars or self.star_density_arcmin2 <= 0.0:
            return []
        side_arcmin = canvas.shape[0] * self.pixel_scale_arcsec / 60.0
        n_stars = int(rng.poisson(self.star_density_arcmin2 * side_arcmin ** 2))
        assert self.stellar_prior is not None
        precise = self._sim.config.precise_stars
        records = inject_random_stars(
            canvas, rng, n_stars=n_stars,
            stellar_prior=self.stellar_prior, positions=self.star_positions, precise=precise)
        if self._bright_prior is not None:
            records += inject_bright_stars(
                canvas, rng, prior=self._bright_prior, stellar_prior=self.stellar_prior,
                mag_min=self.infield_bright_mag_min,
                pixel_scale_arcsec=self.pixel_scale_arcsec, positions=self.star_positions,
                precise=precise)
        return records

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
        lo, hi = TRAIN_GALAXY_FLUX_SCALE_RANGE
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
        """The observation with single-band NISP artifacts pasted in, masked, or both, as the mode says.

        Only pasting draws random numbers.
        """
        masked = self.nisp_artefacts in nisp_artefacts.MASKING
        if self._artefact_library is not None:
            lr = self._artefact_library.inject(lr, rng, masked=masked)
        return nisp_artefacts.mask_field(lr)[0] if masked else lr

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
        if min(field.shape[:2]) < self.hr_crop_size:
            raise ValueError(f"field {field.shape[:2]} smaller than the HR crop {self.hr_crop_size}")
        rng = self._rng()
        field = self._blur_galaxies(field, rng)
        field = self._scale_galaxies(field, rng)
        field = self._add_smooth_light(field, rng)

        # The stars stay on their own plane, because saturation treats them
        # differently from galaxy light.
        stars = np.zeros_like(field)
        records = self._inject_stars(stars, rng)
        scene = Image(data=field, pixel_scale_arcsec=self.pixel_scale_arcsec,
                      band_names=band_names, is_clean=True)
        observed, truth = self._sim.process(
            scene, rng, star_hr_4ch=stars, star_positions=self.star_positions,
            star_points=star_points(records))
        lr = self._nisp_artefacts(np.asarray(observed.data, np.float32), rng)
        target = np.asarray(truth.data, np.float32)
        # Blurring before the crops are cut keeps their borders free of edge effects.
        hr = blur_target_array(
            target, self.target_fwhm_arcsec,
            pixel_scale_arcsec=self.pixel_scale_arcsec,
        )

        return self._cut(lr, hr, rng)

    def _cut(self, lr: np.ndarray, hr: np.ndarray,
             rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Cut ``crops_per_field`` random crops of both images, at whole LR pixels."""
        c, s = self.hr_crop_size, self.scale
        lr_crops = np.empty((self.crops_per_field, c // s, c // s, lr.shape[-1]), np.float32)
        hr_crops = np.empty((self.crops_per_field, c, c, hr.shape[-1]), np.float32)
        max_x = (hr.shape[0] - c) // s * s
        max_y = (hr.shape[1] - c) // s * s
        for k in range(self.crops_per_field):
            x = int(rng.integers(0, max_x + 1)) // s * s
            y = int(rng.integers(0, max_y + 1)) // s * s
            hr_crops[k] = hr[x: x + c, y: y + c, :]
            lr_crops[k] = lr[x // s: (x + c) // s, y // s: (y + c) // s, :]
        return lr_crops, hr_crops


def _simulator(observation: _Observation, psf_sets: dict[str, PSFSet] | None,
               simulator: ObservationSimulator | EuclidForwardModel | None) -> ObservationSimulator:
    """Return the given simulator, or the one that ``observation`` describes."""
    if simulator is None:
        if psf_sets is None:
            raise ValueError("give psf_sets, a PSFSet for every band, or a simulator")
        return observation.simulator(psf_sets)
    ignored = observation.changed() if psf_sets is None else ["psf_sets", *observation.changed()]
    if ignored:
        raise ValueError(f"the simulator has its own {', '.join(ignored)}; set them there")
    if isinstance(simulator, EuclidForwardModel):
        return simulator.simulator
    if not isinstance(simulator, ObservationSimulator):
        raise TypeError("simulator must be an ObservationSimulator or an EuclidForwardModel, got "
                        f"{type(simulator).__name__}")
    return simulator
