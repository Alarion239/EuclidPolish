"""The observation model of Euclid: a clean four-band scene in, the merged mosaics out.

Every band reaches the network on one 0.10 arcsec grid. The light is modeled there too, because the
empirical PSFs of the mosaics already contain the detector sampling and the mosaic interpolation. The noise
starts on the detector grid of the band (0.10 arcsec for VIS, 0.30 for NISP) and is resampled like the
exposures of a mosaic.

:meth:`ObservationSimulator.process` goes through these stages; docs/forward_model.md has the details and
the order of the random draws:

1. convolve the scene with one draw of the PSF, stamp the stars, sum 2x2 pixels;
2. add the light of bright stars beyond the PSF stamp, if asked for;
3. add noise, then detector artifacts and the wing of a distant star;
4. blank what no exposure measured: bright star cores and the rest, all bands together.

The clean target keeps all four bands, and its band ``k`` is band ``k`` of the observation.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from euclid_polish.config import BandConfig, Config
from euclid_polish.image import Image, Role
from euclid_polish.instrument import EUCLID, Instrument
from euclid_polish.photometry import ab_mag_to_electrons, electrons_to_ab_mag
from euclid_polish.provenance.defaults import mint_id
from euclid_polish.provenance.records import Stamp
from euclid_polish.psf import PSF
from euclid_polish.psf.model import ElasticWarp, EnsemblePSF, PSFModel, as_psf_model
from euclid_polish.psf.psf_library import (
    make_gaussian_psf,
    psf_side_pixels_for_band,
)
from euclid_polish.psf.psf_set import PSFSample, PSFSet
from euclid_polish.sky.observation.blank_pixels import BAND_NAMES as BLANK_MASK_BAND_NAMES
from euclid_polish.sky.observation.blank_pixels import BlankPixelModel
from euclid_polish.sky.observation.bright_stars import (
    FarFieldParams,
    OffFieldPrior,
    TrailParams,
    draw_jitter,
    draw_off_field_stars,
    draw_trail_masks,
    far_field_flux,
    join_radii,
    load_far_field_params,
    load_off_field_prior,
    load_trail_params,
    render_far_field,
    ridge_reach_arcsec,
    spike_ridges,
    trail_axis,
)
from euclid_polish.sky.observation.field_variations import (
    DepthVariation,
    DistantStarWing,
    add_distant_star_wings,
    draw_distant_star_wings,
)
from euclid_polish.sky.observation.mer_noise_levels import load_mer_noise_levels
from euclid_polish.sky.observation.noise import (
    MosaicNoise,
    MosaicNoiseState,
    NoiseTextureJitter,
    apply_archive_noise,
    inject_mosaic_artifacts,
)
from euclid_polish.sky.observation.optics import convolve_stars, stamp_kernels
from euclid_polish.sky.observation.parts import (
    Artifact,
    NoiseModel,
    apply_artifacts,
    apply_noise,
    check_artifacts,
    check_noise,
    pixel_scatter,
)
from euclid_polish.sky.observation.saturation import (
    StarSaturationModel,
    apply_saturation_masking,
)

if TYPE_CHECKING:
    from euclid_polish.sky.observation.artifacts import ArtifactConfig

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ObservationSimulatorConfig:
    """Settings of :class:`ObservationSimulator`.

    The field names and the class defaults are stored with every record set, so neither may change. The
    defaults are not what training uses: :data:`euclid_polish.forward.RECIPES` has the named combinations.

    Parameters
    ----------
    add_noise : bool
        Add the noise of the delivered mosaics.
    add_artifacts : bool
        Add cosmic rays, hot and dead pixels, streaks and distant-star wings. Needs noise.
    add_saturation : bool
        Lose the cores of saturated stars.
    nisp_resample_kernel : str
        Has no effect, because every band is delivered on the same grid. It is part of stored settings.
    hr_pixel_scale : float
        Pixel scale of the scene in arcsec. 0.10 must be a whole multiple of it.
    artifact_config : ArtifactConfig, optional
        Rates of the detector artifacts. None means the calibrated ones.
    noise_model : str
        Name of the noise model, stored so that training can refuse records made with another one. It
        cannot be chosen.
    draw_mer_noise_levels : bool
        Draw the sky noise of a scene from the levels measured at Q1 positions, one position for all
        bands. Off uses the median level of every band.
    noise_texture_exposures : tuple of int, optional
        Range of the number of exposures in the stack, drawn per scene and band. None takes the number
        from the noise level.
    noise_texture_white_max : float
        Largest white share of the per-pixel noise variance, with ``noise_texture_exposures``.
    randomize_psf : bool
        Draw one member of the PSF set per scene, weighted by star count. Off uses the mean of the set.
    psf_unrotated_prob : float
        Probability that the drawn PSF is not rolled by a random angle.
    psf_warp_prob, psf_warp_alpha_max, psf_warp_sigma : float
        Elastic deformation of the drawn PSF, see :class:`~euclid_polish.psf.ElasticWarp`.
    saturation_mask_prob : float
        Probability that a source just above the well turns into a rectangular blackout. 1 blacks out
        every one.
    saturation_mask_prob_bright : float
        The same for the brightest sources. Below ``saturation_mask_prob`` it has no effect.
    saturation_mask_ramp_well_ratios : tuple of float
        Peak over well where the probability starts to rise from the first value, and where it reaches
        the second. Between them it is linear in the logarithm.
    blank_pixels : str, optional
        Blank the pixels that no exposure measured, star cores included, at the rates of this release
        (see :mod:`~euclid_polish.sky.observation.blank_pixels`). This replaces the rectangular blackout.
        None or ``"off"`` keeps the blackout; ``"off"`` is stored as None.
    add_distant_star_wings : bool
        Let a very bright star far outside the field cast a straight wing through it.
    distant_star_wing_probability : float
        Probability of such a wing in a scene. The other ``distant_star_wing_*`` fields are ranges of its
        amplitude in units of the noise, and of its width and fading length in LR pixels.
    bright_star_far_field : bool
        Draw the measured halo and spikes of stars beyond the PSF stamp. Star kernels are scaled so that
        kernel and far field keep the flux, and galaxy light is scaled alike; its own far field is far
        below the noise and not drawn.
    nisp_psf_taper : bool
        Taper the NISP kernels at ``bright_star_join_arcsec`` instead of at their edge. The stamps have a
        flat pedestal with 7 to 9% of the flux at 10 to 26 arcsec, where real H stars have about 0.9%.
        This puts that light back into the core, so it changes the NISP photometry of every source.
    bright_star_join_arcsec : tuple of float
        Radii between which the kernel hands over to the far field. Kernels and real stars agree at 3 to
        6 arcsec; beyond about 7 the kernels are too bright.
    bright_star_min_peak_sigma : float
        The far field is drawn only where it exceeds this fraction of the median sky noise of a pixel.
    off_field_stars : bool
        Draw the light that stars outside the field send into it, at the counts of the DR1 Wide survey.
        Needs ``bright_star_far_field`` and replaces the distant-star wings.
    off_field_min_peak_sigma : float
        The same limit as ``bright_star_min_peak_sigma`` for these stars. It also sets how far out they
        are drawn.
    bright_star_trails : bool
        Blank the bleed trails (VIS) and persistence trails (NISP) of bright stars. Needs
        ``blank_pixels``.
    add_noise_variation : bool
        Vary the depth between fields and put pointing seams in some. The ``noise_global_*`` and
        ``noise_region_*`` fields are explained in
        :class:`~euclid_polish.sky.observation.field_variations.DepthVariation`.
    """

    add_noise: bool = True
    add_artifacts: bool = True
    add_saturation: bool = True
    nisp_resample_kernel: str = Config.NISP_RESAMPLE_KERNEL
    hr_pixel_scale: float = Config.DEFAULT_PIXEL_SCALE
    artifact_config: ArtifactConfig | None = None
    noise_model: str = Config.NOISE_MODEL
    draw_mer_noise_levels: bool = True
    noise_texture_exposures: tuple[int, int] | None = None
    noise_texture_white_max: float = 0.0
    randomize_psf: bool = True
    psf_unrotated_prob: float = 1.0
    psf_warp_prob: float = 0.0
    psf_warp_alpha_max: float = 0.0
    psf_warp_sigma: float = 3.0
    saturation_mask_prob: float = 1.0
    saturation_mask_prob_bright: float = Config.SATURATION_MASK_PROB_BRIGHT
    saturation_mask_ramp_well_ratios: tuple[float, float] = (
        Config.SATURATION_MASK_RAMP_WELL_RATIOS
    )
    blank_pixels: str | None = None
    add_distant_star_wings: bool = True
    distant_star_wing_probability: float = 0.20
    distant_star_wing_amplitude_sigma_min: float = 2.5
    distant_star_wing_amplitude_sigma_max: float = 8.0
    distant_star_wing_width_min_lr_pix: float = 0.8
    distant_star_wing_width_max_lr_pix: float = 2.0
    distant_star_wing_fade_length_min_lr_pix: float = 60.0
    distant_star_wing_fade_length_max_lr_pix: float = 220.0
    bright_star_far_field: bool = False
    nisp_psf_taper: bool = False
    bright_star_join_arcsec: tuple[float, float] = (4.5, 6.5)
    bright_star_min_peak_sigma: float = 0.02
    off_field_stars: bool = False
    off_field_min_peak_sigma: float = 0.05
    bright_star_trails: bool = False
    add_noise_variation: bool = True
    noise_global_scale_min: float = 0.99
    noise_global_scale_max: float = 1.01
    noise_region_probability: float = 0.10
    noise_region_fraction_min: float = 0.25
    noise_region_fraction_max: float = 0.50
    noise_region_step_min: float = 1.10
    noise_region_step_max: float = 1.45

    def __post_init__(self) -> None:
        if self.blank_pixels == "off":
            self.blank_pixels = None
        if self.nisp_resample_kernel not in ("bilinear", "cubic"):
            raise ValueError(
                f"nisp_resample_kernel must be 'bilinear' or 'cubic'; "
                f"got {self.nisp_resample_kernel!r}"
            )
        if self.hr_pixel_scale <= 0:
            raise ValueError("hr_pixel_scale must be positive")
        if self.noise_model != Config.NOISE_MODEL:
            raise ValueError(
                f"noise_model must be {Config.NOISE_MODEL!r}; it identifies the "
                f"implemented noise model and cannot be chosen (got "
                f"{self.noise_model!r})"
            )
        if not 0.0 <= float(self.psf_warp_prob) <= 1.0:
            raise ValueError("psf_warp_prob must be in [0, 1]")
        if float(self.psf_warp_alpha_max) < 0.0:
            raise ValueError("psf_warp_alpha_max must be >= 0")
        if float(self.psf_warp_sigma) <= 0.0:
            raise ValueError("psf_warp_sigma must be > 0")
        if not 0.0 <= float(self.saturation_mask_prob) <= 1.0:
            raise ValueError("saturation_mask_prob must be in [0, 1]")
        if not 0.0 <= float(self.saturation_mask_prob_bright) <= 1.0:
            raise ValueError("saturation_mask_prob_bright must be in [0, 1]")
        ratios = tuple(
            float(value) for value in self.saturation_mask_ramp_well_ratios
        )
        if len(ratios) != 2 or not 0.0 < ratios[0] < ratios[1]:
            raise ValueError(
                "saturation_mask_ramp_well_ratios must be (start, full) "
                "with 0 < start < full"
            )
        self.saturation_mask_ramp_well_ratios = (ratios[0], ratios[1])
        if not 0.0 <= float(self.distant_star_wing_probability) <= 1.0:
            raise ValueError("distant_star_wing_probability must be in [0, 1]")
        if not (
            0.0 < float(self.distant_star_wing_amplitude_sigma_min)
            <= float(self.distant_star_wing_amplitude_sigma_max)
        ):
            raise ValueError(
                "distant-star wing amplitudes must satisfy 0 < min <= max"
            )
        if not (
            0.0 < float(self.distant_star_wing_width_min_lr_pix)
            <= float(self.distant_star_wing_width_max_lr_pix)
        ):
            raise ValueError(
                "distant-star wing widths must satisfy 0 < min <= max"
            )
        if not (
            0.0 < float(self.distant_star_wing_fade_length_min_lr_pix)
            <= float(self.distant_star_wing_fade_length_max_lr_pix)
        ):
            raise ValueError(
                "distant-star wing fade lengths must satisfy 0 < min <= max"
            )
        join = tuple(float(value) for value in self.bright_star_join_arcsec)
        if len(join) != 2 or not 0.0 < join[0] < join[1]:
            raise ValueError(
                "bright_star_join_arcsec must be (r_in, r_out) with 0 < r_in < r_out"
            )
        self.bright_star_join_arcsec = (join[0], join[1])
        if float(self.bright_star_min_peak_sigma) < 0.0:
            raise ValueError("bright_star_min_peak_sigma must be >= 0")
        if self.off_field_stars and not self.bright_star_far_field:
            raise ValueError("off_field_stars needs bright_star_far_field")
        if not float(self.off_field_min_peak_sigma) > 0.0:
            raise ValueError("off_field_min_peak_sigma must be > 0")
        if self.bright_star_trails and not self.blank_pixels:
            raise ValueError("bright_star_trails needs blank_pixels (a release)")
        depth_variation(self)                        # checks its own ranges


def depth_variation(config: ObservationSimulatorConfig) -> DepthVariation:
    """The depth variation that the ``noise_global_*`` and ``noise_region_*`` fields describe."""
    return DepthVariation(
        global_scale=(float(config.noise_global_scale_min), float(config.noise_global_scale_max)),
        region_probability=float(config.noise_region_probability),
        region_fraction=(float(config.noise_region_fraction_min), float(config.noise_region_fraction_max)),
        region_step=(float(config.noise_region_step_min), float(config.noise_region_step_max)),
    )


def mosaic_noise(config: ObservationSimulatorConfig) -> MosaicNoise:
    """The noise of the delivered mosaics with the settings of ``config``."""
    texture = None
    if config.noise_texture_exposures is not None:
        low, high = config.noise_texture_exposures
        texture = NoiseTextureJitter(exposures=(low, high), white_max=float(config.noise_texture_white_max))
    return MosaicNoise(
        measured_levels=config.draw_mer_noise_levels,
        variation=depth_variation(config) if config.add_noise_variation else None,
        texture=texture,
    )


# ---------------------------------------------------------------------------
# PSF helpers
# ---------------------------------------------------------------------------

def default_psf_for_band(band: BandConfig, hr_pixel_scale: float) -> PSF:
    """A Gaussian of the band's nominal FWHM, on a stamp sized for it, as a stand-in for a measured PSF."""
    side = psf_side_pixels_for_band(band, hr_pixel_scale)
    return make_gaussian_psf(band.psf_fwhm_arcsec, hr_pixel_scale, size=side)


def _complete_sets(
    psf_sets_by_band: Mapping[str, PSFSet] | None,
    psfs_by_band: Mapping[str, PSF] | None,
    instrument: Instrument,
    gaussian_fallback: bool,
) -> dict[str, PSFSet]:
    """One set for every band, or an error that names what is wrong.

    Sets win over single PSFs, and the order of the result follows the two mappings: the draws come from
    the first of the largest sets.
    """
    sets = dict(psf_sets_by_band or {})
    for name, psf in (psfs_by_band or {}).items():
        sets.setdefault(name, PSFSet.from_psfs([psf]))
    names = instrument.band_names
    unknown = [name for name in sets if name not in names]
    if unknown:
        raise ValueError(f"unknown PSF bands {unknown}; {instrument.name} has {', '.join(names)}")
    missing = [name for name in names if name not in sets]
    if missing and not gaussian_fallback:
        raise ValueError(
            f"no PSF for {', '.join(missing)}. Give one for every band of {', '.join(names)}, or pass "
            "gaussian_fallback=True to use Gaussians of the nominal width")
    if missing:
        log.warning("no PSF for %s: using Gaussians of the nominal width", ", ".join(missing))
    for name in missing:
        sets[name] = PSFSet.from_psfs(
            [default_psf_for_band(instrument[name], instrument.hr_scale_arcsec)])
    return sets


def _config_of_model(
    config: ObservationSimulatorConfig, psf: PSFModel
) -> ObservationSimulatorConfig:
    """``config`` with the PSF fields that say what ``psf`` does, because a model brings its own draw."""
    if not isinstance(psf, EnsemblePSF):
        if not config.randomize_psf:
            raise ValueError(
                "randomize_psf=False needs the mean of a set of kernels, which "
                f"{type(psf).__name__} does not have")
        return replace(config, psf_unrotated_prob=1.0, psf_warp_prob=0.0)
    warp = psf.warp or ElasticWarp(prob=0.0, alpha_max=0.0)
    return replace(config, psf_unrotated_prob=psf.unrotated_prob, psf_warp_prob=warp.prob,
                   psf_warp_alpha_max=warp.alpha_max, psf_warp_sigma=warp.sigma)


# ---------------------------------------------------------------------------
# Forward model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _BrightStars:
    """Stars whose far field is drawn, one entry per star.

    ``row`` and ``column`` are whole HR pixels and may lie outside the field. ``flux_e`` has shape
    ``(N, C)``. The jitters are factors on the halo and on the spikes, shared by the bands.
    """

    row: np.ndarray
    column: np.ndarray
    flux_e: np.ndarray
    halo_jitter: np.ndarray
    spike_jitter: np.ndarray


@dataclass(frozen=True)
class _SceneDraws:
    """What all bands of one scene share."""

    wings: tuple[DistantStarWing, ...]
    noise_state: Any                                 # MosaicNoiseState, or what a custom noise model drew
    psf_sample: Any                                  # None for the mean kernel of a set
    field_stars: _BrightStars | None
    off_field_stars: _BrightStars | None


class ObservationSimulator:
    """Turn clean four-band scenes into what Euclid's mosaics show.

    The PSF comes in one of three forms: ``psf``, or the mappings ``psf_sets_by_band`` and
    ``psfs_by_band``, which may be mixed.

    Parameters
    ----------
    psfs_by_band : dict of str to PSF, optional
        One fixed kernel per band.
    config : ObservationSimulatorConfig, optional
        What to simulate. The defaults of the class are not the training recipe; see
        :data:`euclid_polish.forward.RECIPES`.
    psf_sets_by_band : dict of str to PSFSet, optional
        Several kernels per band. Every scene draws one, the same member in all bands. A band that is in
        both mappings takes its set.
    psf : PSFModel or anything :func:`~euclid_polish.psf.as_psf_model` takes, optional
        A :class:`~euclid_polish.psf.PSFModel` brings its own roll and warp, and the ``psf_*`` fields of
        :attr:`config` then say what it does. Any other form follows the fields of ``config``.
    gaussian_fallback : bool, optional
        Use a Gaussian of the nominal width, with a logged warning, for a band without a PSF. Without
        this a missing band is an error.
    noise_model : NoiseModel, optional
        Replaces the noise of the mosaics, whatever ``config.add_noise`` says. It draws from its own
        child of the random stream.
    extra_artifacts : sequence of Artifact, optional
        Applied last, in list order, from another child of the random stream.

    Attributes
    ----------
    config : ObservationSimulatorConfig
        The settings in use.
    instrument : Instrument
        The Euclid bands, with the HR grid of ``config.hr_pixel_scale``.

    Raises
    ------
    ValueError
        If a band has no PSF or an unknown name, or 0.10 arcsec is no whole multiple of the HR scale.
    """

    def __init__(
        self,
        psfs_by_band: Mapping[str, PSF] | None = None,
        config: ObservationSimulatorConfig | None = None,
        *,
        psf_sets_by_band: Mapping[str, PSFSet] | None = None,
        psf: Any = None,
        gaussian_fallback: bool = False,
        noise_model: NoiseModel | None = None,
        extra_artifacts: Sequence[Artifact] = (),
    ) -> None:
        self.config = config or ObservationSimulatorConfig()
        self.instrument = EUCLID.replace(hr_scale_arcsec=self.config.hr_pixel_scale)
        self._psf = self._resolve_psf(psfs_by_band, psf_sets_by_band, psf, gaussian_fallback)
        self._noise_model = None if noise_model is None else check_noise(noise_model)
        self._mosaic = mosaic_noise(self.config)
        self._extra_artifacts = check_artifacts(extra_artifacts)
        # Far field: per band the join annulus, the expected share of the flux
        # beyond it, and the level below which it is not drawn.
        self._far_params: FarFieldParams | None = None
        self._far_join: dict[str, tuple[float, float]] = {}
        self._far_flux: dict[str, float] = {}
        self._far_floor_e: dict[str, float] = {}
        self._far_ridges: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._off_prior: OffFieldPrior | None = None
        self._off_reach = np.zeros(0)
        self._off_floor_e: dict[str, float] = {}
        self._trail_params: TrailParams | None = None
        if self.config.bright_star_trails:
            self._sets_of(self._psf)                 # the trails follow the spikes of the kernels
            self._trail_params = load_trail_params()
        if self.config.bright_star_far_field or self.config.nisp_psf_taper:
            self._setup_far_field()
        if self.config.off_field_stars:
            self._setup_off_field()
        self._sat_model = StarSaturationModel() if self.config.add_saturation else None
        self._blank_model = (BlankPixelModel(self.config.blank_pixels)
                             if self.config.blank_pixels else None)

    @property
    def psf(self) -> PSFModel:
        """The PSF in use, with the tapers that the configuration asks for."""
        return self._psf

    @property
    def noise_model(self) -> NoiseModel | None:
        """The noise in use, None without noise."""
        if self._noise_model is not None:
            return self._noise_model
        return self._mosaic if self.config.add_noise else None

    def _resolve_psf(
        self,
        psfs_by_band: Mapping[str, PSF] | None,
        psf_sets_by_band: Mapping[str, PSFSet] | None,
        psf: Any,
        gaussian_fallback: bool,
    ) -> PSFModel:
        if psf is None:
            sets: Mapping[str, PSFSet] = _complete_sets(
                psf_sets_by_band, psfs_by_band, self.instrument, gaussian_fallback)
        elif psfs_by_band is not None or psf_sets_by_band is not None:
            raise ValueError("give the PSF once: psf, or psfs_by_band and psf_sets_by_band")
        else:
            model = as_psf_model(psf, self.instrument)
            if isinstance(psf, PSFModel) or not isinstance(model, EnsemblePSF):
                self.config = _config_of_model(self.config, model)
                return model
            sets = model.sets
        cfg = self.config
        return EnsemblePSF(
            sets, instrument=self.instrument,
            unrotated_prob=float(cfg.psf_unrotated_prob),
            warp=ElasticWarp(float(cfg.psf_warp_prob), float(cfg.psf_warp_alpha_max),
                             float(cfg.psf_warp_sigma)))

    @staticmethod
    def _sets_of(psf: PSFModel) -> Mapping[str, PSFSet]:
        if not isinstance(psf, EnsemblePSF):
            raise ValueError(
                "bright_star_far_field, nisp_psf_taper, off_field_stars and bright_star_trails need "
                f"measured kernels (EnsemblePSF), got {type(psf).__name__}")
        return psf.sets

    # ------------------------------------------------------------------ #
    # Bright stars beyond the PSF stamp
    # ------------------------------------------------------------------ #

    def _setup_far_field(self) -> None:
        """Taper the kernels at their join annulus and price the far field.

        VIS, and NISP with ``nisp_psf_taper``, join at ``bright_star_join_arcsec``. NISP without it keeps
        its stamp and joins just inside the stamp's own edge taper.
        """
        cfg = self.config
        if cfg.bright_star_far_field:
            self._far_params = load_far_field_params()
            table = load_mer_noise_levels()
            self._far_floor_e = {
                b: float(cfg.bright_star_min_peak_sigma) * float(np.median(table.levels_e[:, i]))
                for i, b in enumerate(table.bands)}
        sets = dict(self._sets_of(self._psf))
        for band in self.instrument.bands:
            nisp = band.name != Config.BAND_VIS.name
            taper_nisp = nisp and cfg.nisp_psf_taper
            if not (cfg.bright_star_far_field or taper_nisp):
                continue
            pset = sets[band.name]
            half = 0.5 * min(pset.shape) * pset.pixel_scale
            requested = cfg.bright_star_join_arcsec
            if nisp and not taper_nisp:
                edge = Config.PSF_TAPER_INNER_FRAC * half
                requested = (edge - (requested[1] - requested[0]), edge)
            r_in, r_out = join_radii(half, requested, Config.PSF_TAPER_INNER_FRAC)
            sets[band.name] = pset.radially_tapered(r_in, r_out)
            self._far_join[band.name] = (r_in, r_out)
            if self._far_params is not None:
                self._far_flux[band.name] = far_field_flux(
                    self._far_params.bands[band.name], self._far_params, r_in, r_out)
        assert isinstance(self._psf, EnsemblePSF)
        self._psf = EnsemblePSF(sets, instrument=self.instrument, warp=self._psf.warp,
                                unrotated_prob=self._psf.unrotated_prob)

    def _ridges_for(self, band: BandConfig, psf: PSF,
                    psf_sample: PSFSample | None) -> tuple[np.ndarray, np.ndarray]:
        """Angles and heights of the spikes of a scene kernel.

        Cached per band, member and roll; the elastic warp barely moves them.
        """
        key = (band.name,
               None if psf_sample is None else int(psf_sample.index),
               None if psf_sample is None else psf_sample.angle)
        hit = self._far_ridges.get(key)
        if hit is None:
            n_spikes = self._far_params.n_spikes if self._far_params is not None else 6
            hit = spike_ridges(psf.data, psf.pixel_scale, n_spikes)
            self._far_ridges[key] = hit
        return hit

    def _vis_ridges(self, psf_sample: PSFSample | None) -> tuple[np.ndarray, np.ndarray]:
        """The spikes of the scene's VIS kernel before its warp."""
        band = Config.BAND_VIS
        pset = self._sets_of(self._psf)[band.name]
        if psf_sample is None:
            psf = pset.mean()
        else:
            psf = pset.psfs[min(int(psf_sample.index), pset.n - 1)]
            if psf_sample.angle is not None:
                psf = psf.rotated(float(psf_sample.angle), order=3)
        return self._ridges_for(band, psf, psf_sample)

    def _apply_trails(
        self,
        lr_stack: np.ndarray,
        rng: np.random.Generator,
        draws: _SceneDraws,
        star_data: np.ndarray | None,
    ) -> None:
        """Zero the blank trails of the scene's bright stars in place."""
        assert self._trail_params is not None
        k_vis = self.instrument.index(Config.BAND_VIS.name)
        ys, xs, flux = [], [], []
        if star_data is not None:
            rows, columns = np.nonzero(star_data[..., k_vis])
            ys.append(rows)
            xs.append(columns)
            flux.append(star_data[rows, columns, k_vis])
        if draws.off_field_stars is not None:
            ys.append(draws.off_field_stars.row)
            xs.append(draws.off_field_stars.column)
            flux.append(draws.off_field_stars.flux_e[:, k_vis])
        if not ys:
            return
        hy, hx = np.concatenate(ys), np.concatenate(xs)
        f_vis = np.asarray(np.concatenate(flux), np.float64)
        keep = f_vis > 0.0
        mags = np.asarray(electrons_to_ab_mag(f_vis[keep], Config.BAND_VIS), np.float64).reshape(-1)
        limit = max(self._trail_params.vis_mag_max, self._trail_params.nisp_mag_max)
        if not np.any(mags < limit):
            return
        angles, rel = self._vis_ridges(draws.psf_sample)
        axis = trail_axis(angles, rel, self._trail_params.axis_offset_deg)
        mask = draw_trail_masks(
            rng, self._trail_params, lr_stack.shape[:2],
            self._on_lr_grid(hy[keep]), self._on_lr_grid(hx[keep]), mags, axis,
            band_names=self.instrument.band_names,
            pixel_scale_arcsec=self.instrument.lr_scale_arcsec,
        )
        lr_stack[mask] = 0.0

    def _on_lr_grid(self, hr_position: np.ndarray) -> np.ndarray:
        """LR pixel coordinate of an HR pixel coordinate; pixel centers are whole numbers on both."""
        return (hr_position + 0.5) / float(self.instrument.rebin) - 0.5

    def _setup_off_field(self) -> None:
        """Load the counts and, per magnitude bin, how far beyond the field its brightest star reaches in."""
        assert self._far_params is not None
        prior = load_off_field_prior()
        table = load_mer_noise_levels()
        sigma = {b: float(np.median(table.levels_e[:, i])) for i, b in enumerate(table.bands)}
        ratio = {b: float(np.percentile(prior.colour_ratios[:, j], 95))
                 for j, b in enumerate(prior.colour_bands)}
        ratio[Config.BAND_VIS.name] = 1.0
        frac = float(self.config.off_field_min_peak_sigma)
        reach = []
        for mag in prior.mag_lo:
            vis_e = float(ab_mag_to_electrons(float(mag), Config.BAND_VIS))
            reach.append(max(
                ridge_reach_arcsec(self._far_params.bands[b], self._far_params,
                                   vis_e * ratio[b], frac * sigma[b])
                for b in self.instrument.band_names))
        self._off_prior = prior
        self._off_reach = np.asarray(reach)
        self._off_floor_e = {b: frac * sigma[b] for b in self.instrument.band_names}

    def _draw_off_field(
        self, field_shape: tuple[int, int], rng: np.random.Generator,
    ) -> _BrightStars | None:
        """One scene's stars outside the field, None without any."""
        assert self._off_prior is not None and self._far_params is not None
        prior = self._off_prior
        ys, xs, mags, colour = draw_off_field_stars(
            rng, prior, self._off_reach, field_shape, self.config.hr_pixel_scale)
        if ys.size == 0:
            return None
        flux = np.empty((ys.size, len(self.instrument.bands)))
        vis_e = np.asarray(ab_mag_to_electrons(mags, Config.BAND_VIS), np.float64)
        flux[:, self.instrument.index(Config.BAND_VIS.name)] = vis_e
        for j, name in enumerate(prior.colour_bands):
            flux[:, self.instrument.index(name)] = vis_e * prior.colour_ratios[colour, j]
        halo_jitter, spike_jitter = draw_jitter(int(ys.size), self._far_params, rng)
        return _BrightStars(np.round(ys).astype(np.int64), np.round(xs).astype(np.int64), flux,
                            halo_jitter, spike_jitter)

    def _draw_field_stars(
        self, star_data: np.ndarray, rng: np.random.Generator,
    ) -> _BrightStars | None:
        """The stars of the scene with one draw of their far-field amplitudes, None without any."""
        assert self._far_params is not None
        rows, columns = np.nonzero(np.any(star_data != 0.0, axis=-1))
        if not rows.size:
            return None
        halo_jitter, spike_jitter = draw_jitter(int(rows.size), self._far_params, rng)
        return _BrightStars(rows, columns, star_data[rows, columns], halo_jitter, spike_jitter)

    def _far_field_lr(
        self,
        k: int,
        groups: Sequence[tuple[_BrightStars, float]],
        psf: PSF,
        psf_sample: PSFSample | None,
        lr_shape: tuple[int, int],
    ) -> np.ndarray:
        """Far-field light of band ``k`` on the LR grid, for groups of stars with their lowest level."""
        assert self._far_params is not None
        band = self.instrument.bands[k]
        angles, rel = self._ridges_for(band, psf, psf_sample)
        r_in, r_out = self._far_join[band.name]
        return render_far_field(
            lr_shape,
            self._on_lr_grid(np.concatenate([stars.row for stars, _ in groups])),
            self._on_lr_grid(np.concatenate([stars.column for stars, _ in groups])),
            np.concatenate([np.asarray(stars.flux_e[:, k], np.float64) for stars, _ in groups]),
            self._far_params.bands[band.name], self._far_params,
            pixel_scale_arcsec=self.config.hr_pixel_scale * float(self.instrument.rebin),
            angles=angles, rel=rel, r_in=r_in, r_out=r_out,
            halo_jitter=np.concatenate([stars.halo_jitter for stars, _ in groups]),
            spike_jitter=np.concatenate([stars.spike_jitter for stars, _ in groups]),
            min_peak_e=np.concatenate([np.full(stars.row.size, floor) for stars, floor in groups]),
        )

    def warm_up(self) -> None:
        """Compile the numba kernel of the elastic warp for the dtype of these PSFs.

        A parent process calls this once before it forks its workers. They then inherit the compiled
        kernel instead of compiling it on their first field.
        """
        name = self.instrument.band_names[0]
        psf = self._psf.kernel(name, self._psf.sample(np.random.default_rng(0)))
        psf.elastic_warp(1.0, 1.0, seed=0)

    # ------------------------------------------------------------------ #
    @staticmethod
    def sum_rebin(arr_2d: np.ndarray, factor: int) -> np.ndarray:
        """Sum blocks of ``factor`` x ``factor`` pixels; rows and columns that fill no block are dropped."""
        return Image.rebin_array(
            arr_2d, int(factor), trim_remainder=True,
        )

    # ------------------------------------------------------------------ #
    # Stages of one scene
    # ------------------------------------------------------------------ #

    @property
    def target_lr_pixel_scale_arcsec(self) -> float:
        """Pixel scale of the observation in arcsec."""
        return self.instrument.lr_scale_arcsec

    def _draw_scene(
        self,
        hr_shape: tuple[int, int],
        star_data: np.ndarray | None,
        rng: np.random.Generator,
        noise_rng: np.random.Generator | None,
    ) -> _SceneDraws:
        """Draw what all bands share. The order of the draws is fixed; see docs/forward_model.md."""
        cfg = self.config
        lr_shape = (hr_shape[0] // self.instrument.rebin, hr_shape[1] // self.instrument.rebin)
        wings: tuple[DistantStarWing, ...] = ()
        if (self.noise_model is not None and cfg.add_artifacts and cfg.add_distant_star_wings
                and not cfg.off_field_stars):
            wings = draw_distant_star_wings(
                lr_shape, rng,
                probability=cfg.distant_star_wing_probability,
                amplitude_sigma_min=cfg.distant_star_wing_amplitude_sigma_min,
                amplitude_sigma_max=cfg.distant_star_wing_amplitude_sigma_max,
                width_min_lr_pix=cfg.distant_star_wing_width_min_lr_pix,
                width_max_lr_pix=cfg.distant_star_wing_width_max_lr_pix,
                fade_length_min_lr_pix=cfg.distant_star_wing_fade_length_min_lr_pix,
                fade_length_max_lr_pix=cfg.distant_star_wing_fade_length_max_lr_pix,
            )
        noise_state: Any = MosaicNoiseState()
        if self._noise_model is not None:
            assert noise_rng is not None
            noise_state = self._noise_model.draw(lr_shape, self.instrument, noise_rng)
        elif cfg.add_noise:
            noise_state = self._mosaic.draw(lr_shape, self.instrument, rng)
        psf_sample = self._psf.sample(rng) if cfg.randomize_psf else None
        field_stars = (self._draw_field_stars(star_data, rng)
                       if self._far_params is not None and star_data is not None else None)
        off_field_stars = (self._draw_off_field(hr_shape, rng)
                           if self._off_prior is not None else None)
        return _SceneDraws(wings, noise_state, psf_sample, field_stars, off_field_stars)

    def _observe_optics(
        self, k: int, scene: np.ndarray, stars: np.ndarray | None, draws: _SceneDraws,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Band ``k`` after PSF and rebinning, without noise, and the part of it that is star light.

        Saturation looks at these planes, so a cosmic ray cannot black out a star-sized patch.
        """
        band = self.instrument.bands[k]
        psf = self._psf.kernel(band.name, draws.psf_sample)
        far_share = self._far_flux.get(band.name, 0.0)
        hr_e = psf.convolved_with(scene)
        if far_share > 0.0:
            hr_e *= np.float32(1.0 - far_share)
        star_e = None
        in_field = stars is not None and bool(np.any(stars))
        if stars is not None and in_field:
            core = stars * np.float32(1.0 - far_share) if far_share > 0.0 else stars
            star_e = convolve_stars(core, psf)
            hr_e += star_e
        off_field = draws.off_field_stars
        if off_field is not None:
            spill = stamp_kernels(hr_e.shape, off_field.row, off_field.column,
                                  off_field.flux_e[:, k] * (1.0 - far_share), psf)
            hr_e += spill
            star_e = spill if star_e is None else star_e + spill

        signal_e = self.sum_rebin(hr_e, self.instrument.rebin)
        if star_e is None:
            return signal_e, None
        star_signal_e = self.sum_rebin(star_e, self.instrument.rebin)
        groups = []
        if draws.field_stars is not None and in_field:
            groups.append((draws.field_stars, self._far_floor_e[band.name]))
        if off_field is not None:
            groups.append((off_field, self._off_floor_e[band.name]))
        if groups and band.name in self._far_flux:
            far_e = self._far_field_lr(k, groups, psf, draws.psf_sample, signal_e.shape)
            signal_e = signal_e + far_e
            star_signal_e = star_signal_e + far_e
        return signal_e, star_signal_e

    def _add_band_noise(
        self,
        signal_e: np.ndarray,
        band: BandConfig,
        draws: _SceneDraws,
        rng: np.random.Generator,
        noise_rng: np.random.Generator | None,
    ) -> np.ndarray:
        """One band with its noise, detector artifacts and distant-star wing."""
        cfg = self.config
        if self._noise_model is not None:
            assert noise_rng is not None
            lr_e = apply_noise(self._noise_model, signal_e, band, draws.noise_state, noise_rng)
            if cfg.add_artifacts:
                lr_e = inject_mosaic_artifacts(
                    lr_e, band, rng, cfg.artifact_config, pixel_sigma_e=pixel_scatter(lr_e - signal_e))
        elif cfg.add_noise:
            lr_e = apply_archive_noise(
                signal_e, band, rng,
                add_artifacts=cfg.add_artifacts,
                artifact_config=cfg.artifact_config,
                noise_scale_map=draws.noise_state.scale_maps.get(band.name),
                sky_rms_e=draws.noise_state.sky_rms_e.get(band.name),
                noise_texture=self._mosaic.texture,
            )
        else:
            lr_e = signal_e
        if draws.wings:
            lr_e = add_distant_star_wings(
                lr_e, draws.wings, local_sigma_e=pixel_scatter(lr_e - signal_e))
        return lr_e.astype(np.float32, copy=False)

    def apply_saturation(
        self,
        lr_stack: np.ndarray,
        trigger_stack: np.ndarray,
        rng: np.random.Generator,
        star_trigger_stack: np.ndarray | None = None,
    ) -> None:
        """Black out saturated sources of ``lr_stack`` in place.

        ``trigger_stack`` is the pre-noise optical signal that decides which
        sources saturate; ``star_trigger_stack`` is the star plane's share of
        it, which lets galaxy light saturate at the extended well (see
        :func:`apply_saturation_masking`). Uses this simulator's well depths
        and blackout probabilities, and does nothing when saturation is off.
        """
        if self._sat_model is None:
            return
        apply_saturation_masking(
            lr_stack, self._sat_model, rng,
            band_names=self.instrument.band_names,
            trigger_4ch=trigger_stack,
            star_trigger_4ch=star_trigger_stack,
            mask_probability=self.config.saturation_mask_prob,
            bright_mask_probability=self.config.saturation_mask_prob_bright,
            bright_well_ratios=self.config.saturation_mask_ramp_well_ratios,
        )

    def apply_blank_pixels(
        self,
        lr_stack: np.ndarray,
        rng: np.random.Generator,
        sky_levels: dict[str, float] | None = None,
        trigger_stack: np.ndarray | None = None,
        star_trigger_stack: np.ndarray | None = None,
    ) -> None:
        """Zero the pixels of ``lr_stack`` that no exposure measured.

        With ``add_saturation`` and the scene's pre-noise ``trigger_stack``
        (and the stars' share of it) the cores of bright stars are among
        them, in all four bands; the other blanks fall on NISP only.

        A release with persistence light (``"dr1_light"``) also adds the
        unmasked afterglow beside and between the masked persistence to the
        NISP bands, scaled by the scene's sky noise level; VIS and the HR
        target never get it.

        Fewer exposures leave more blanks, so the scene's exposure count
        follows its depth: where its H sky noise level (``sky_levels``) sits
        among the measured sky positions, from the shallowest (0) to the
        deepest (1). Without a level the depth is drawn at random. Does
        nothing unless ``config.blank_pixels`` names a release. The draws
        come last from ``rng``, so the rest of the field is the same with
        and without blanks.
        """
        if self._blank_model is None:
            return
        level = (sky_levels or {}).get("H_E")
        if level is None:
            depth = float(rng.random())
        else:
            table = load_mer_noise_levels()
            measured = table.levels_e[:, table.bands.index("H_E")]
            depth = float((np.sum(measured > level) + rng.random()) / (len(measured) + 1))
        cores = self._sat_model is not None and trigger_stack is not None
        blank, light, _ = self._blank_model.draw_with_light(
            lr_stack.shape[:2], depth, rng,
            trigger=trigger_stack if cores else None,
            star_trigger=star_trigger_stack if cores else None,
        )
        for k, name in enumerate(BLANK_MASK_BAND_NAMES):
            plane = lr_stack[..., self.instrument.index(name)]
            if light is not None and light[..., k].any():
                # Persistence light comes in units of the band's MER RMS level.
                level = (sky_levels or {}).get(name)
                plane += light[..., k] * float(
                    self.instrument[name].mer_rms_e if level is None else level)
            plane[blank[..., k]] = 0.0

    # ------------------------------------------------------------------ #
    # Whole scenes
    # ------------------------------------------------------------------ #

    def apply(self, hr: Image, rng: np.random.Generator | None = None, *, store: Any = None) -> Image:
        """Observe a scene and return only the observation, stamped with the scene as its parent.

        Parameters
        ----------
        hr : Image
            Clean scene, as for :meth:`process`.
        rng : numpy.random.Generator, optional
            Random source. None draws a fresh seed.
        store : optional
            Provenance store that hands out the id.

        Returns
        -------
        Image
            Shape ``(H // rebin, W // rebin, 4)``, electrons, role ``lr``.
        """
        if rng is None:
            rng = np.random.default_rng()
        lr_img, _hr_out = self.process(hr, rng)
        parent = hr.stamp.id if hr.stamp is not None else None
        parents = tuple(p for p in (parent,) if p is not None)
        return lr_img.with_role(Role.LR).with_stamp(
            Stamp(id=mint_id(store), parents=parents, schema_version=3,
                  subset=hr.subset))

    def _check_scene(self, hr_4ch: Image, star_hr_4ch: np.ndarray | None) -> np.ndarray | None:
        """Raise ValueError if the scene does not fit; return the star plane as float32."""
        if abs(hr_4ch.pixel_scale_arcsec - self.config.hr_pixel_scale) > 1e-4:
            raise ValueError(
                f"hr_4ch.pixel_scale_arcsec={hr_4ch.pixel_scale_arcsec} does not "
                f"match forward.hr_pixel_scale={self.config.hr_pixel_scale}"
            )
        if hr_4ch.band_names != self.instrument.band_names:
            raise ValueError(
                f"hr_4ch.band_names={hr_4ch.band_names} must equal {self.instrument.band_names}"
            )
        if star_hr_4ch is None:
            return None
        star_data = np.asarray(star_hr_4ch, np.float32)
        if star_data.shape != hr_4ch.data.shape:
            raise ValueError(
                f"star_hr_4ch shape {star_data.shape} must match HR scene "
                f"shape {hr_4ch.data.shape}"
            )
        return star_data

    def process(
        self,
        hr_4ch: Image,
        rng: np.random.Generator | None = None,
        *,
        star_hr_4ch: np.ndarray | None = None,
    ) -> tuple[Image, Image]:
        """Observe one scene.

        Parameters
        ----------
        hr_4ch : Image
            Clean scene, shape ``(H, W, 4)`` in stack electrons per HR pixel, bands VIS, Y_E, J_E, H_E.
        rng : numpy.random.Generator, optional
            Random source. None draws a fresh seed.
        star_hr_4ch : ndarray, shape (H, W, 4), electrons, optional
            The stars, each in one pixel. They go through the same PSF as the scene. Giving them apart
            lets saturation tell star cores from galaxy light, and lets the caller choose a target
            without stars.

        Returns
        -------
        lr : Image
            The observation, shape ``(H // rebin, W // rebin, 4)`` in electrons with the sky subtracted.
            Pixels without data are 0.
        hr : Image
            The clean target: scene plus stars, trimmed to whole LR pixels.
        """
        star_data = self._check_scene(hr_4ch, star_hr_4ch)
        if rng is None:
            rng = np.random.default_rng()
        # Children leave the stream of the built-in stages as it is. They are
        # made in this order so that extra artifacts do not change the noise.
        noise_rng = rng.spawn(1)[0] if self._noise_model is not None else None
        artifact_rng = rng.spawn(1)[0] if self._extra_artifacts else None

        rebin = self.instrument.rebin
        height, width = (n // rebin * rebin for n in hr_4ch.data.shape[:2])
        scene = hr_4ch.data[:height, :width, :]
        if star_data is not None:
            star_data = star_data[:height, :width, :]
        draws = self._draw_scene((height, width), star_data, rng, noise_rng)

        observed, signals, star_signals = [], [], []
        for k, band in enumerate(self.instrument.bands):
            signal_e, star_signal_e = self._observe_optics(
                k, scene[..., k], None if star_data is None else star_data[..., k], draws)
            observed.append(self._add_band_noise(signal_e, band, draws, rng, noise_rng))
            signals.append(signal_e.astype(np.float32, copy=False))
            star_signals.append(np.zeros_like(signals[-1]) if star_signal_e is None
                                else star_signal_e.astype(np.float32, copy=False))
        lr_stack = np.stack(observed, axis=-1)
        trigger_stack = np.stack(signals, axis=-1)
        # Without a star plane nobody can tell star cores from galaxy light.
        star_trigger_stack = (
            np.stack(star_signals, axis=-1)
            if star_data is not None or draws.off_field_stars is not None else None)

        if self._blank_model is None:
            self.apply_saturation(lr_stack, trigger_stack, rng, star_trigger_stack)
        else:
            sky_levels = None if self._noise_model is not None else draws.noise_state.sky_rms_e
            self.apply_blank_pixels(lr_stack, rng, sky_levels, trigger_stack, star_trigger_stack)
            if self._trail_params is not None:
                self._apply_trails(lr_stack, rng, draws, star_data)
        if artifact_rng is not None:
            lr_stack = apply_artifacts(
                lr_stack, trigger_stack, self._extra_artifacts, self.instrument, artifact_rng)

        target = scene.astype(np.float32, copy=True)
        if star_data is not None:
            target += star_data
        wcs = hr_4ch.fits_wcs
        lr_img = Image(
            data=lr_stack,
            pixel_scale_arcsec=self.instrument.lr_scale_arcsec,
            band_names=self.instrument.band_names,
            is_clean=False,
            fits_wcs=None if wcs is None else wcs.scaled(1.0 / rebin),
            index=hr_4ch.index,
            subset=hr_4ch.subset,
        )
        hr_img = Image(
            data=target,
            pixel_scale_arcsec=hr_4ch.pixel_scale_arcsec,
            band_names=self.instrument.band_names,
            is_clean=True,
            fits_wcs=wcs,
            index=hr_4ch.index,
            subset=hr_4ch.subset,
            metadata=hr_4ch.metadata,
        )
        return lr_img, hr_img
