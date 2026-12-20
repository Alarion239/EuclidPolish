"""Settings of the observation model, and the noise that they describe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from euclid_polish.config import Config
from euclid_polish.sky.observation.field_variations import DepthVariation
from euclid_polish.sky.observation.noise import MosaicNoise, NoiseTextureJitter

if TYPE_CHECKING:
    from euclid_polish.sky.observation.artifacts import ArtifactConfig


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
