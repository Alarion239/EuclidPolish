"""Settings of the scene generator."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from euclid_polish.instrument import EUCLID
from euclid_polish.settings import get_settings
from euclid_polish.sky.generation.mer_aperture import GAUSSIAN_IN_STAMP, VIS_APERTURES
from euclid_polish.sky.observation.bright_star_recipe import TRAIN_INFIELD_BRIGHT_MAG_MIN
from euclid_polish.tng.renderer import renderer_fingerprint, rendering_name
from euclid_polish.tng.settings import TNGSettings


def default_radius_manifest_path() -> str:
    """The radius manifest of the TNG atlas in the data folder of the settings now."""
    return os.path.join(get_settings().data_dir, "_tng_infographics", "tng_radius_manifest.json")


@dataclass
class SkySimulatorConfig:
    """Field-level config for the multi-band simulator.

    ``galaxy_density_arcmin2`` controls a single Euclid-conditioned TNG
    population.
    """
    image_size:               int   = 256     # HR pixels
    pixel_scale:              float = EUCLID.hr_scale_arcsec     # arcsec/pix
    # How the 2-FWHM aperture of the MER catalog is modeled, which turns the drawn magnitude of a galaxy into
    # its total flux: "gaussian_in_stamp" or "star_growth" (mer_aperture.py, with the size of the effect).
    vis_aperture:             str   = GAUSSIAN_IN_STAMP
    # Galaxies per arcmin², used only when no activated population calibration gives its own integral.
    galaxy_density_arcmin2:   float = 100.0
    # Galaxy centers outside the saved field are proposed out to half the
    # 32-block WDSR receptive field (69 LR pixels; half ≈ 3.4 arcsec = 68 HR
    # pixels).  A source-specific 4 R_e reach test rejects irrelevant
    # proposals before donor selection or TNG rendering.
    galaxy_off_field_padding_hr_pix: int = 68
    # Calibration-only master density. With a shared field seed, lower-density
    # runs are exact nested thinnings of the same master source proposals.
    galaxy_thinning_max_density_arcmin2: float | None = None
    # The atlas and its radius manifest; by default in the data folder of the settings at construction.
    tng_galaxy_dir:           str   = field(default_factory=lambda: get_settings().path("tng_skirt_dir"))
    tng_properties_csv:       str   = ""
    tng_radius_manifest_path: str   = field(default_factory=default_radius_manifest_path)
    # The TNG switches; by default those of the environment when the config is made.
    tng: TNGSettings = field(default_factory=TNGSettings.from_environment)
    # The renderer's identity under ``tng``, frozen into generation provenance; not a setting of its own.
    tng_radius_rendering: str = field(init=False)
    tng_radius_renderer_fingerprint: str = field(init=False)
    strict_population_artifacts: bool = False
    # Stars: the stellar density of the Wide Survey, 5000 per square degree (≈ 1.389/arcmin²).
    star_density_arcmin2:     float = 5.0e3 / 3600.0
    star_prior_payload:       dict | None = None
    # Stars brighter than the stellar law's bright end (VIS 12) down to
    # ``infield_bright_mag_min``, at the DR1 Wide counts (off_field_stars.py).
    infield_bright_stars:     bool  = False
    infield_bright_mag_min:   float = TRAIN_INFIELD_BRIGHT_MAG_MIN
    # Lenses: about 3 per 512 x 512 HR field. This is a training choice: the sky has ~1e-2 per arcmin² at
    # Euclid's VIS depth.
    lens_density_arcmin2:     float = 16.5
    # Velocity-dispersion truncation (km/s) of a deflector without a stellar mass.
    lens_sigma_v_min_kms:     float = 150.0
    lens_sigma_v_max_kms:     float = 350.0
    # Smallest Einstein radius of a TNG lens, in apparent half-light radii of the lens: smaller ones hide
    # the arcs in the lens light. A stamp cannot be shrunk, so such draws are rejected.
    lens_theta_e_min_re_ratio: float = 1.2
    lens_require_showable:    bool  = False

    def __post_init__(self) -> None:
        self.tng_radius_rendering = rendering_name(self.tng.star_mask)
        self.tng_radius_renderer_fingerprint = renderer_fingerprint(
            self.tng.star_mask, self.tng.halflight_radius)

    def validate(self) -> tuple[bool, str | None]:
        if self.image_size <= 0:
            return False, "image_size must be positive"
        if self.pixel_scale <= 0:
            return False, "pixel_scale must be positive"
        if min(self.galaxy_density_arcmin2,
               self.star_density_arcmin2, self.lens_density_arcmin2) < 0:
            return False, "densities must be non-negative"
        if (
            isinstance(self.galaxy_off_field_padding_hr_pix, bool)
            or not isinstance(
                self.galaxy_off_field_padding_hr_pix, (int, np.integer)
            )
            or self.galaxy_off_field_padding_hr_pix < 0
        ):
            return False, "galaxy_off_field_padding_hr_pix must be a non-negative integer"
        if (
            self.galaxy_thinning_max_density_arcmin2 is not None
            and self.galaxy_thinning_max_density_arcmin2
            < self.galaxy_density_arcmin2
        ):
            return False, (
                "galaxy_thinning_max_density_arcmin2 must be >= "
                "galaxy_density_arcmin2"
            )
        if not (0.0 < self.lens_sigma_v_min_kms < self.lens_sigma_v_max_kms):
            return False, ("lens_sigma_v_min_kms must be in "
                           "(0, lens_sigma_v_max_kms)")
        if self.lens_theta_e_min_re_ratio <= 0.0:
            return False, "lens_theta_e_min_re_ratio must be > 0"
        if self.vis_aperture not in VIS_APERTURES:
            return False, f"vis_aperture must be one of {', '.join(VIS_APERTURES)}"
        return True, None
