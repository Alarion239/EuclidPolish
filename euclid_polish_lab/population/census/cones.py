"""Census positions around the stars that are saved on this machine."""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path
from typing import Any

from euclid_polish.config import Config
from euclid_polish_lab.population.fields.geometry import FIELD_AREA_ARCMIN2

#: A cone covers the area of 200 compared image fields.
DEFAULT_CONE_RADIUS_ARCMIN = math.sqrt((200 * FIELD_AREA_ARCMIN2) / math.pi)


def select_star_cone_centers(
    *,
    count: int = 6,
    radius_arcmin: float = DEFAULT_CONE_RADIUS_ARCMIN,
    stars_csv: str | Path | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Choose saved stars at random whose cones do not overlap.

    Parameters
    ----------
    count : int
        Number of cones.
    radius_arcmin : float
        Radius of each cone; the centers are at least two radii apart.
    stars_csv : path, optional
        Catalog with ``id``, ``ra``, ``dec`` and ``magnitude``; the saved Euclid stars by default.
    seed : int, optional
        Seed of the order in which the stars are tried.

    Returns
    -------
    list of dict
        ``star_id``, ``ra``, ``dec`` and ``magnitude`` of each center.
    """
    path = Path(stars_csv or Path(Config.DATA_DIR) / "euclid_stars" / "stars.csv")
    candidates = _star_positions(path)
    if not candidates:
        raise ValueError(f"No usable star positions in {path}")
    requested = int(count)
    if requested < 1:
        raise ValueError("count must be at least 1")
    if requested > len(candidates):
        raise ValueError(
            f"Requested {requested} cones but only {len(candidates)} "
            "unique star positions are available"
        )
    random.Random(seed).shuffle(candidates)
    minimum_separation = 2.0 * float(radius_arcmin)
    chosen: list[dict[str, Any]] = []
    for candidate in candidates:
        if all(_separation_arcmin(candidate, previous) >= minimum_separation for previous in chosen):
            chosen.append(candidate)
            if len(chosen) == requested:
                return chosen
    raise ValueError(
        f"Only {len(chosen)} non-overlapping cones of radius "
        f"{radius_arcmin:g} arcmin fit around the saved star positions"
    )


def _star_positions(path: Path) -> list[dict[str, Any]]:
    """The readable stars of a catalog, the first one at each position."""
    positions: dict[tuple[float, float], dict[str, Any]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                star = {
                    "star_id": str(row["id"]),
                    "ra": float(row["ra"]),
                    "dec": float(row["dec"]),
                    "magnitude": float(row["magnitude"]),
                }
            except (KeyError, TypeError, ValueError):
                continue
            positions.setdefault((star["ra"], star["dec"]), star)
    return list(positions.values())


def _separation_arcmin(first: dict[str, Any], second: dict[str, Any]) -> float:
    ra1, ra2 = math.radians(first["ra"]), math.radians(second["ra"])
    dec1, dec2 = math.radians(first["dec"]), math.radians(second["dec"])
    cosine = (
        math.sin(dec1) * math.sin(dec2)
        + math.cos(dec1) * math.cos(dec2) * math.cos(ra1 - ra2)
    )
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine)))) * 60.0
