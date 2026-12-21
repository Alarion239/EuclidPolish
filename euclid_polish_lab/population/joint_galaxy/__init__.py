"""Joint analytical COSMOS--Euclid galaxy population calibration.

The latent population follows the classical bivariate construction: an
evolving Schechter luminosity function multiplied by a lognormal physical-size
distribution at fixed luminosity and redshift.  COSMOS constrains the latent
redshift dependence.  Euclid observes the same population after a photometric
response, a resolution-limited size response, and a surface-brightness-aware
selection function.

The cached COSMOS product does not contain rest-frame magnitudes.  Consequently
``M_eff = m_F814W - DM(z)`` is an observed-F814W absolute-like coordinate and
the fitted ``M_star`` evolution absorbs the mean K-correction.  This is kept
explicit in every artifact; it must not be interpreted as a rest-frame LF.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from euclid_polish._lazy import attach

if TYPE_CHECKING:
    from euclid_polish_lab.population.joint_galaxy.catalogs import (
        read_cosmos_population as read_cosmos_population,
    )
    from euclid_polish_lab.population.joint_galaxy.catalogs import (
        read_euclid_population as read_euclid_population,
    )
    from euclid_polish_lab.population.joint_galaxy.catalogs import read_phz_population as read_phz_population
    from euclid_polish_lab.population.joint_galaxy.count_statistics import (
        negative_binomial_nll as negative_binomial_nll,
    )
    from euclid_polish_lab.population.joint_galaxy.count_statistics import (
        signed_negative_binomial_residual as signed_negative_binomial_residual,
    )
    from euclid_polish_lab.population.joint_galaxy.count_statistics import (
        signed_poisson_residual as signed_poisson_residual,
    )
    from euclid_polish_lab.population.joint_galaxy.euclid_response import (
        euclid_flux_error_model as euclid_flux_error_model,
    )
    from euclid_polish_lab.population.joint_galaxy.euclid_response import (
        fit_euclid_response as fit_euclid_response,
    )
    from euclid_polish_lab.population.joint_galaxy.euclid_response import (
        predict_euclid_histogram as predict_euclid_histogram,
    )
    from euclid_polish_lab.population.joint_galaxy.grids import (
        BRIGHT_TRANSFER_MAG_MAX as BRIGHT_TRANSFER_MAG_MAX,
    )
    from euclid_polish_lab.population.joint_galaxy.grids import COSMOS_AREA_ARCMIN2 as COSMOS_AREA_ARCMIN2
    from euclid_polish_lab.population.joint_galaxy.grids import COSMOS_FIT_MAG_MAX as COSMOS_FIT_MAG_MAX
    from euclid_polish_lab.population.joint_galaxy.grids import COSMOS_FIT_MAG_MIN as COSMOS_FIT_MAG_MIN
    from euclid_polish_lab.population.joint_galaxy.grids import COSMOS_FIT_Z_MAX as COSMOS_FIT_Z_MAX
    from euclid_polish_lab.population.joint_galaxy.grids import COSMOS_FIT_Z_MIN as COSMOS_FIT_Z_MIN
    from euclid_polish_lab.population.joint_galaxy.grids import EUCLID_LOG_RE_EDGES as EUCLID_LOG_RE_EDGES
    from euclid_polish_lab.population.joint_galaxy.grids import EUCLID_MAG_EDGES as EUCLID_MAG_EDGES
    from euclid_polish_lab.population.joint_galaxy.grids import LATENT_LOG_RE_EDGES as LATENT_LOG_RE_EDGES
    from euclid_polish_lab.population.joint_galaxy.grids import LATENT_MAG_EDGES as LATENT_MAG_EDGES
    from euclid_polish_lab.population.joint_galaxy.grids import LATENT_Z_EDGES as LATENT_Z_EDGES
    from euclid_polish_lab.population.joint_galaxy.grids import LF_MAG_EDGES as LF_MAG_EDGES
    from euclid_polish_lab.population.joint_galaxy.grids import LF_Z_EDGES as LF_Z_EDGES
    from euclid_polish_lab.population.joint_galaxy.grids import (
        TNG_DRAW_VIS_MAG_EDGES as TNG_DRAW_VIS_MAG_EDGES,
    )
    from euclid_polish_lab.population.joint_galaxy.latent_population import (
        latent_population_cube as latent_population_cube,
    )
    from euclid_polish_lab.population.joint_galaxy.latent_population import (
        tng_draw_population_cube as tng_draw_population_cube,
    )
    from euclid_polish_lab.population.joint_galaxy.luminosity_function import (
        fit_schechter_evolution as fit_schechter_evolution,
    )
    from euclid_polish_lab.population.joint_galaxy.physical_conditionals import (
        fit_physical_conditionals as fit_physical_conditionals,
    )
    from euclid_polish_lab.population.joint_galaxy.physical_conditionals import (
        validate_physical_conditionals as validate_physical_conditionals,
    )
    from euclid_polish_lab.population.joint_galaxy.redshift_correction import (
        fit_phz_redshift_correction as fit_phz_redshift_correction,
    )
    from euclid_polish_lab.population.joint_galaxy.results import EuclidResponseFit as EuclidResponseFit
    from euclid_polish_lab.population.joint_galaxy.results import (
        SchechterEvolutionFit as SchechterEvolutionFit,
    )
    from euclid_polish_lab.population.joint_galaxy.results import SizeEvolutionFit as SizeEvolutionFit
    from euclid_polish_lab.population.joint_galaxy.results import fit_payload as fit_payload
    from euclid_polish_lab.population.joint_galaxy.size_relation import (
        fit_size_evolution as fit_size_evolution,
    )

__getattr__, __dir__, __all__ = attach(__name__, {
    "catalogs": ["read_cosmos_population", "read_euclid_population", "read_phz_population"],
    "count_statistics": [
        "negative_binomial_nll", "signed_negative_binomial_residual", "signed_poisson_residual",
    ],
    "euclid_response": ["euclid_flux_error_model", "fit_euclid_response", "predict_euclid_histogram"],
    "grids": [
        "BRIGHT_TRANSFER_MAG_MAX", "COSMOS_AREA_ARCMIN2", "COSMOS_FIT_MAG_MAX", "COSMOS_FIT_MAG_MIN",
        "COSMOS_FIT_Z_MAX", "COSMOS_FIT_Z_MIN", "EUCLID_LOG_RE_EDGES", "EUCLID_MAG_EDGES",
        "LATENT_LOG_RE_EDGES", "LATENT_MAG_EDGES", "LATENT_Z_EDGES", "LF_MAG_EDGES", "LF_Z_EDGES",
        "TNG_DRAW_VIS_MAG_EDGES",
    ],
    "latent_population": ["latent_population_cube", "tng_draw_population_cube"],
    "luminosity_function": ["fit_schechter_evolution"],
    "physical_conditionals": ["fit_physical_conditionals", "validate_physical_conditionals"],
    "redshift_correction": ["fit_phz_redshift_correction"],
    "results": ["EuclidResponseFit", "SchechterEvolutionFit", "SizeEvolutionFit", "fit_payload"],
    "size_relation": ["fit_size_evolution"],
})
