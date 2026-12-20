"""Bright stars of the observation model, from four modules.

* :mod:`~euclid_polish.sky.observation.far_field`: halo and spikes beyond the PSF stamp;
* :mod:`~euclid_polish.sky.observation.off_field_stars`: counts of the stars around and inside a field;
* :mod:`~euclid_polish.sky.observation.bright_star_trails`: their blank trails;
* :mod:`~euclid_polish.sky.observation.bright_star_recipe`: the setting that switches these parts.

``bright_star_params.json`` holds the measured numbers of the first three.
"""

# Analysis scripts outside the repository import all of these names from here.
from euclid_polish.sky.observation.bright_star_recipe import (
    RECIPE_ON,
    RECIPE_PIECES,
    canonical_bright_star_recipe,
    parse_bright_star_recipe,
)
from euclid_polish.sky.observation.bright_star_trails import (
    TrailParams,
    draw_trail_masks,
    load_trail_params,
    strip_mask,
    trail_axis,
)
from euclid_polish.sky.observation.far_field import (
    PARAMS_PATH,
    SPIKE_ANNULUS_ARCSEC,
    FarFieldBand,
    FarFieldParams,
    draw_jitter,
    far_field_flux,
    join_radii,
    join_weight,
    load_far_field_params,
    render_far_field,
    spike_ridges,
)
from euclid_polish.sky.observation.off_field_stars import (
    OffFieldPrior,
    draw_infield_bright_magnitudes,
    draw_off_field_stars,
    load_off_field_prior,
    ridge_reach_arcsec,
)

__all__ = [
    "PARAMS_PATH", "RECIPE_ON", "RECIPE_PIECES", "SPIKE_ANNULUS_ARCSEC", "FarFieldBand", "FarFieldParams",
    "OffFieldPrior", "TrailParams", "canonical_bright_star_recipe", "draw_infield_bright_magnitudes",
    "draw_jitter", "draw_off_field_stars", "draw_trail_masks", "far_field_flux", "join_radii", "join_weight",
    "load_far_field_params", "load_off_field_prior", "load_trail_params", "parse_bright_star_recipe",
    "render_far_field", "ridge_reach_arcsec", "spike_ridges", "strip_mask", "trail_axis",
]
