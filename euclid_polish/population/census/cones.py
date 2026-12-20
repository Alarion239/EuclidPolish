"""Census positions around the stars that are saved on this machine."""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path
from typing import Any

from euclid_polish.config import Config
from euclid_polish.population.fields.geometry import FIELD_AREA_ARCMIN2

DEFAULT_CONE_RADIUS_ARCMIN = math.sqrt((200 * FIELD_AREA_ARCMIN2) / math.pi)


def select_star_cone_centers(
    *,
    count: int = 6,
    radius_arcmin: float = DEFAULT_CONE_RADIUS_ARCMIN,
    stars_csv: str | Path | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Randomly select non-overlapping, archive-known positions from stars.csv."""
    path = Path(stars_csv or Path(Config.DATA_DIR) / "euclid_stars" / "stars.csv")
    candidates: list[dict[str, Any]] = []
    seen_positions: set[tuple[float, float]] = set()
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                candidate = {
                    "star_id": str(row["id"]),
                    "ra": float(row["ra"]),
                    "dec": float(row["dec"]),
                    "magnitude": float(row["magnitude"]),
                }
            except (KeyError, TypeError, ValueError):
                continue
            position = (candidate["ra"], candidate["dec"])
            if position not in seen_positions:
                seen_positions.add(position)
                candidates.append(candidate)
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
    shuffled = list(candidates)
    random.Random(seed).shuffle(shuffled)

    def separation(a: dict[str, Any], b: dict[str, Any]) -> float:
        ra1, ra2 = math.radians(a["ra"]), math.radians(b["ra"])
        d1, d2 = math.radians(a["dec"]), math.radians(b["dec"])
        cosine = (
            math.sin(d1) * math.sin(d2)
            + math.cos(d1) * math.cos(d2) * math.cos(ra1 - ra2)
        )
        return math.degrees(
            math.acos(max(-1.0, min(1.0, cosine)))
        ) * 60.0

    minimum_separation = 2.0 * float(radius_arcmin)
    chosen: list[dict[str, Any]] = []
    for candidate in shuffled:
        if all(
            separation(candidate, previous) >= minimum_separation
            for previous in chosen
        ):
            chosen.append(candidate)
            if len(chosen) == requested:
                break
    if len(chosen) < requested:
        raise ValueError(
            f"Only {len(chosen)} non-overlapping cones of radius "
            f"{radius_arcmin:g} arcmin fit around the saved star positions"
        )
    return chosen
