"""Settings of the scene generator."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from euclid_polish.config import Config
from euclid_polish.instrument import EUCLID
from euclid_polish.sky.observation.bright_star_recipe import TRAIN_INFIELD_BRIGHT_MAG_MIN
from euclid_polish.tng.renderer import TNG_RADIUS_RENDERER_FINGERPRINT, TNG_RADIUS_RENDERING


@dataclass
class SkySimulatorConfig:
    """Field-level config for the multi-band simulator.

    ``galaxy_density_arcmin2`` controls a single Euclid-conditioned TNG
    population.
    """
    image_size:               int   = 256     # HR pixels
    pixel_scale:              float = EUCLID.hr_scale_arcsec     # arcsec/pix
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
    tng_galaxy_dir:           str   = Config.TNG_SKIRT_DIR
    tng_properties_csv:       str   = ""
    tng_radius_manifest_path: str   = os.path.join(
        Config.DATA_DIR, "_tng_infographics", "tng_radius_manifest.json"
    )
    # Frozen into generation provenance; not a user-selectable setting.
    tng_radius_rendering: str = field(
        default=TNG_RADIUS_RENDERING, init=False,
    )
    tng_radius_renderer_fingerprint: str = field(
        default=TNG_RADIUS_RENDERER_FINGERPRINT, init=False,
    )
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
        return True, None
