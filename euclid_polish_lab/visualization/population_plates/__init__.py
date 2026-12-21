"""Plates of the fitted galaxy and star populations, for the console and the paper.

The plates draw stored results. They never fit anything or ask an archive, so an exported figure shows
exactly the data that was reviewed.
"""

from euclid_polish_lab.visualization.population_plates.galaxy_distributions import (
    render_galaxy_distribution_plate,
)
from euclid_polish_lab.visualization.population_plates.galaxy_fit import render_population_atlas
from euclid_polish_lab.visualization.population_plates.stars import render_star_population_calibration

__all__ = [
    "render_galaxy_distribution_plate",
    "render_population_atlas",
    "render_star_population_calibration",
]
