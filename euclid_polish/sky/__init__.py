"""Multi-band sky generation and observation APIs, resolved lazily."""

from __future__ import annotations

from typing import TYPE_CHECKING

from euclid_polish._lazy import attach

if TYPE_CHECKING:
    from euclid_polish.image import Image as Image
    from euclid_polish.sky.generation.cosmos2025 import Cosmos2025Catalog as Cosmos2025Catalog
    from euclid_polish.sky.generation.cosmos2025 import CosmosCatalog as CosmosCatalog
    from euclid_polish.sky.generation.cosmos2025 import GalaxyParams as GalaxyParams
    from euclid_polish.sky.generation.cosmos2025 import open_cosmos2025 as open_cosmos2025
    from euclid_polish.sky.generation.lens_population import LensParams as LensParams
    from euclid_polish.sky.generation.lens_population import einstein_radius_sis as einstein_radius_sis
    from euclid_polish.sky.generation.lens_population import (
        render_lens_to_multiband_canvas as render_lens_to_multiband_canvas,
    )
    from euclid_polish.sky.generation.profiles import add_sersic_to_bands as add_sersic_to_bands
    from euclid_polish.sky.generation.profiles import compute_sersic_stamp as compute_sersic_stamp
    from euclid_polish.sky.generation.profiles import draw_bulge_disk as draw_bulge_disk
    from euclid_polish.sky.generation.profiles import draw_sersic as draw_sersic
    from euclid_polish.sky.generation.profiles import evaluate_sersic_at_coords as evaluate_sersic_at_coords
    from euclid_polish.sky.generation.profiles import sersic_amp_from_flux as sersic_amp_from_flux
    from euclid_polish.sky.generation.profiles import sersic_b_n as sersic_b_n
    from euclid_polish.sky.generation.sky_simulator import SkySimulator as SkySimulator
    from euclid_polish.sky.generation.sky_simulator import SkySimulatorConfig as SkySimulatorConfig
    from euclid_polish.sky.observation.observation_simulator import (
        ObservationSimulator as ObservationSimulator,
    )
    from euclid_polish.sky.observation.observation_simulator import (
        ObservationSimulatorConfig as ObservationSimulatorConfig,
    )
    from euclid_polish.sky.observation.resample import bilinear_upsample as bilinear_upsample
    from euclid_polish.sky.observation.resample import cubic_upsample as cubic_upsample
    from euclid_polish.sky.observation.resample import upsample as upsample

__getattr__, __dir__, __all__ = attach(__name__, {
    ".image": ["Image"],
    "generation.cosmos2025": ["Cosmos2025Catalog", "CosmosCatalog", "GalaxyParams", "open_cosmos2025"],
    "generation.lens_population": ["LensParams", "einstein_radius_sis", "render_lens_to_multiband_canvas"],
    "generation.profiles": [
        "add_sersic_to_bands",
        "compute_sersic_stamp",
        "draw_bulge_disk",
        "draw_sersic",
        "evaluate_sersic_at_coords",
        "sersic_amp_from_flux",
        "sersic_b_n",
    ],
    "generation.sky_simulator": ["SkySimulator", "SkySimulatorConfig"],
    "observation.observation_simulator": ["ObservationSimulator", "ObservationSimulatorConfig"],
    "observation.resample": ["upsample", "bilinear_upsample", "cubic_upsample"],
})
