"""Scene-generation APIs, resolved lazily to keep imports light."""

from __future__ import annotations

from typing import TYPE_CHECKING

from euclid_polish._lazy import attach

if TYPE_CHECKING:
    from euclid_polish.sky.generation.cosmos2025 import Cosmos2025Catalog as Cosmos2025Catalog
    from euclid_polish.sky.generation.cosmos2025 import CosmosCatalog as CosmosCatalog
    from euclid_polish.sky.generation.cosmos2025 import GalaxyParams as GalaxyParams
    from euclid_polish.sky.generation.cosmos2025 import (
        ensure_prefiltered_catalog as ensure_prefiltered_catalog,
    )
    from euclid_polish.sky.generation.cosmos2025 import open_cosmos2025 as open_cosmos2025
    from euclid_polish.sky.generation.gen_provenance import GenerationContext as GenerationContext
    from euclid_polish.sky.generation.gen_provenance import ShardStampPlan as ShardStampPlan
    from euclid_polish.sky.generation.lens_population import LensParams as LensParams
    from euclid_polish.sky.generation.lens_population import einstein_radius_sis as einstein_radius_sis
    from euclid_polish.sky.generation.lens_population import (
        render_lens_to_multiband_canvas as render_lens_to_multiband_canvas,
    )
    from euclid_polish.sky.generation.lens_population import sample_lens_geometry as sample_lens_geometry
    from euclid_polish.sky.generation.phz_galaxy_prior import (
        PhzGalaxyPopulationPrior as PhzGalaxyPopulationPrior,
    )
    from euclid_polish.sky.generation.phz_galaxy_prior import (
        build_phz_galaxy_population_payload as build_phz_galaxy_population_payload,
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
    from euclid_polish.sky.generation.source_catalog import SourceCatalogWriter as SourceCatalogWriter
    from euclid_polish.sky.generation.source_catalog import read_sources as read_sources

__getattr__, __dir__, __all__ = attach(__name__, {
    "cosmos2025": [
        "Cosmos2025Catalog",
        "CosmosCatalog",
        "GalaxyParams",
        "ensure_prefiltered_catalog",
        "open_cosmos2025",
    ],
    "gen_provenance": ["GenerationContext", "ShardStampPlan"],
    "lens_population": [
        "LensParams",
        "einstein_radius_sis",
        "render_lens_to_multiband_canvas",
        "sample_lens_geometry",
    ],
    "phz_galaxy_prior": ["PhzGalaxyPopulationPrior", "build_phz_galaxy_population_payload"],
    "profiles": [
        "add_sersic_to_bands",
        "compute_sersic_stamp",
        "draw_bulge_disk",
        "draw_sersic",
        "evaluate_sersic_at_coords",
        "sersic_amp_from_flux",
        "sersic_b_n",
    ],
    "sky_simulator": ["SkySimulator", "SkySimulatorConfig"],
    "source_catalog": ["SourceCatalogWriter", "read_sources"],
})
