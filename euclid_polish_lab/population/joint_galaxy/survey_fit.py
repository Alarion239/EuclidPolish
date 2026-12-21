"""The fit of one latent population to COSMOS and Euclid together."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from euclid_polish_lab.population.joint_galaxy.euclid_response import fit_euclid_response
from euclid_polish_lab.population.joint_galaxy.grids import (
    EUCLID_CENSORED_LOG_RE_EDGES,
    EUCLID_UNRESOLVED_RADIUS_ARCSEC,
)
from euclid_polish_lab.population.joint_galaxy.latent_population import (
    latent_population_cube,
    tng_draw_population_cube,
)
from euclid_polish_lab.population.joint_galaxy.luminosity_function import fit_schechter_evolution
from euclid_polish_lab.population.joint_galaxy.results import (
    EuclidResponseFit,
    SchechterEvolutionFit,
    SizeEvolutionFit,
)
from euclid_polish_lab.population.joint_galaxy.size_relation import fit_size_evolution


@dataclass(frozen=True)
class SurveyFit:
    """The three fitted stages and what each survey shows beside them.

    Attributes
    ----------
    luminosity, size, response
        The fitted stages.
    cube
        The latent population of :func:`latent_population_cube`.
    draw
        The population before observation, of :func:`tng_draw_population_cube`.
    cosmos_observed, cosmos_predicted
        Number of COSMOS galaxies per redshift and F814W bin.
    euclid_observed
        Weighted number of Euclid galaxies per VIS and radius bin.
    euclid_predicted_density
        The same from the model, per square arcminute.
    euclid_area_arcmin2
        Area of the Euclid sample.
    """

    luminosity: SchechterEvolutionFit
    size: SizeEvolutionFit
    response: EuclidResponseFit
    cube: dict[str, np.ndarray]
    draw: dict[str, np.ndarray]
    cosmos_observed: np.ndarray
    cosmos_predicted: np.ndarray
    euclid_observed: np.ndarray
    euclid_predicted_density: np.ndarray
    euclid_area_arcmin2: float


def fit_surveys(
    cosmos: dict[str, np.ndarray], euclid: dict[str, Any], euclid_area_arcmin2: float,
) -> SurveyFit:
    """Fit luminosity and size to COSMOS, then the response of Euclid to the same population.

    Euclid radii below :data:`EUCLID_UNRESOLVED_RADIUS_ARCSEC` enter only as a number of galaxies.

    Parameters
    ----------
    cosmos : dict
        The sample of :func:`read_cosmos_population`.
    euclid : dict
        The sample of :func:`read_euclid_population`.
    euclid_area_arcmin2 : float
        The area that sample covers.
    """
    magnitude, redshift = np.asarray(cosmos["magnitude"]), np.asarray(cosmos["redshift"])
    luminosity, cosmos_observed, cosmos_predicted = fit_schechter_evolution(magnitude, redshift)
    size = fit_size_evolution(magnitude, redshift, np.asarray(cosmos["radius_arcsec"]))
    cube = latent_population_cube(luminosity, size)
    response, euclid_observed, euclid_predicted_density = fit_euclid_response(
        cube, euclid, area_arcmin2=euclid_area_arcmin2,
        unresolved_policy="censor",
        unresolved_radius_arcsec=EUCLID_UNRESOLVED_RADIUS_ARCSEC,
        log_radius_edges=EUCLID_CENSORED_LOG_RE_EDGES,
    )
    return SurveyFit(
        luminosity=luminosity, size=size, response=response,
        cube=cube, draw=tng_draw_population_cube(cube, response),
        cosmos_observed=cosmos_observed, cosmos_predicted=cosmos_predicted,
        euclid_observed=euclid_observed, euclid_predicted_density=euclid_predicted_density,
        euclid_area_arcmin2=euclid_area_arcmin2,
    )
