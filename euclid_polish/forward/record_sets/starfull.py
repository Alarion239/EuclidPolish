"""A starless scene observed with the stars that were recorded for it."""

from __future__ import annotations

from typing import Any

import numpy as np

from euclid_polish.forward.record_sets.files import sources_path
from euclid_polish.image import Image
from euclid_polish.sky.generation.scene_stars import deposit_star_record, star_points
from euclid_polish.sky.generation.source_catalog import read_sources
from euclid_polish.sky.observation.observation_simulator import ObservationSimulator


def recorded_stars(records_dir: str, split: str) -> dict[int, list[dict[str, Any]]]:
    """``{field index: star records}`` of the fields of a split that have stars; empty without a catalog."""
    stars = {index: [source for source in sources if source.get("type") == "star"]
             for index, sources in read_sources(sources_path(records_dir, split)).items()}
    return {index: records for index, records in stars.items() if records}


def observe_with_stars(simulator: ObservationSimulator, scene: Image,
                       stars: list[dict[str, Any]] | None, rng: np.random.Generator) -> tuple[Image, Image]:
    """``(lr, hr)`` of a starless ``scene`` with its recorded ``stars`` added before the PSF.

    Both show the stars: ``lr`` is the observation and ``hr`` the target at the full resolution.
    """
    star_scene, points, positions = None, None, simulator.config.star_positions
    if stars:
        star_scene = np.zeros_like(scene.data)
        for star in stars:
            deposit_star_record(star_scene, star, positions=positions, precise=simulator.config.precise_stars)
        points = star_points(stars)
    return simulator.process(scene, rng=rng, star_hr_4ch=star_scene, star_positions=positions,
                             star_points=points)


__all__ = ["observe_with_stars", "recorded_stars"]
