"""Random positions on the sky, and the choice of one position per anchor and mosaic."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from euclid_polish_lab.catalog.sky_fields.sphere import random_position_in_cap, separations_deg

__all__ = ["assign_unique_parents", "propose_positions", "uniform_disk_positions"]

Parents = tuple[list[dict[str, Any]], str]


def uniform_disk_positions(
    ra_center_deg: float, dec_center_deg: float, radius_deg: float, n_positions: int,
    *, rng: np.random.Generator,
) -> pd.DataFrame:
    """Uniform random positions in a small disk.

    The disk is drawn on a flat sky, which is good for radii of a few degrees. The RA offset is divided by
    ``cos(dec)`` of the center, so that the density on the sphere stays uniform.

    Returns
    -------
    pandas.DataFrame
        ``id``, ``ra``, ``dec`` and a ``magnitude`` that is always NaN, as readers of a catalog expect one.

    Raises
    ------
    ValueError
        If the center is within about 0.06 deg of a pole.
    """
    cos_dec = float(np.cos(np.deg2rad(dec_center_deg)))
    # cos(90 deg) is 6e-17 and not 0, so a comparison with 0 would let the pole through.
    if cos_dec < 1e-3:
        raise ValueError(
            f"dec_centre_deg={dec_center_deg} too close to a pole "
            "for the flat-sky approximation"
        )

    accepted: list[tuple[float, float]] = []
    # A disk fills pi/4 of its square, so 1.4 times as many draws nearly always suffice in one round.
    while len(accepted) < n_positions:
        n_try = max(8, int((n_positions - len(accepted)) * 1.4))
        dx = rng.uniform(-radius_deg, radius_deg, n_try)
        dy = rng.uniform(-radius_deg, radius_deg, n_try)
        keep = (dx ** 2 + dy ** 2) <= radius_deg ** 2
        accepted += [((ra_center_deg + x / cos_dec) % 360.0, dec_center_deg + y)
                     for x, y in zip(dx[keep], dy[keep], strict=True)]
    accepted = accepted[:n_positions]
    return pd.DataFrame({"id": range(len(accepted)), "ra": [ra for ra, _ in accepted],
                         "dec": [dec for _, dec in accepted], "magnitude": np.nan})


def propose_positions(
    anchors: pd.DataFrame,
    stars: pd.DataFrame,
    *,
    samples_per_anchor: int,
    candidates_per_sample: int,
    jitter_radius_deg: float,
    avoid_star_arcsec: float,
    minimum_sample_separation_arcmin: float,
    seed: int,
) -> pd.DataFrame:
    """Draw ranked candidate positions around every anchor, away from the stars.

    The first candidate of a sample also keeps ``minimum_sample_separation_arcmin`` from the first candidates
    of the samples before it. Candidates of one sample may overlap, since only one of them is used.

    Returns
    -------
    pandas.DataFrame
        ``candidates_per_sample`` rows per sample: ``anchor_id``, ``field``, ``slot``, ``candidate_rank``,
        ``ra``, ``dec`` and ``nearest_support_star_arcsec``.

    Raises
    ------
    ValueError
        If a count is not positive, or the stars leave no room around an anchor.
    """
    if samples_per_anchor < 1 or candidates_per_sample < 1:
        raise ValueError("sample and candidate counts must be positive")
    rng = np.random.default_rng(int(seed))
    star_ra = stars["ra"].to_numpy(dtype=np.float64)
    star_dec = stars["dec"].to_numpy(dtype=np.float64)
    taken: list[tuple[float, float]] = []

    def draw(anchor: dict[Any, Any]) -> tuple[float, float, float] | None:
        """``(ra, dec, distance to the nearest star in arcsec)`` or None if the position is not free."""
        ra, dec = random_position_in_cap(
            float(anchor["ra"]), float(anchor["dec"]), float(jitter_radius_deg), rng)
        nearest_star = float(np.min(separations_deg(ra, dec, star_ra, star_dec))) * 3600.0
        if nearest_star < float(avoid_star_arcsec):
            return None
        if _nearest_arcmin(ra, dec, taken) < float(minimum_sample_separation_arcmin):
            return None
        return ra, dec, nearest_star

    records: list[dict[str, Any]] = []
    for anchor in anchors.to_dict("records"):
        for slot in range(int(samples_per_anchor)):
            candidates: list[tuple[float, float, float]] = []
            for _attempt in range(max(1000, 100 * int(candidates_per_sample))):
                candidate = draw(anchor)
                if candidate is not None:
                    candidates.append(candidate)
                if len(candidates) == int(candidates_per_sample):
                    break
            else:
                raise ValueError(f"Could not draw candidates away from stars near {anchor['anchor_id']}")
            records += [{
                "anchor_id": str(anchor["anchor_id"]),
                "field": str(anchor["field"]),
                "slot": slot,
                "candidate_rank": rank,
                "ra": ra,
                "dec": dec,
                "nearest_support_star_arcsec": nearest_star,
            } for rank, (ra, dec, nearest_star) in enumerate(candidates)]
            taken.append(candidates[0][:2])
    return pd.DataFrame(records)


def _nearest_arcmin(ra: float, dec: float, others: list[tuple[float, float]]) -> float:
    """Distance to the nearest of ``others`` in arcmin, infinite without any."""
    if not others:
        return np.inf
    return float(np.min(separations_deg(
        ra, dec, np.asarray([other[0] for other in others]), np.asarray([other[1] for other in others]),
    ))) * 60.0


def assign_unique_parents(
    candidates: pd.DataFrame,
    *,
    cutout_radius_deg: float,
    minimum_sample_separation_arcmin: float,
    parent_resolver: Callable[[float, float, float], Parents],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Choose the first usable candidate of every sample, each from a mosaic of its own.

    Parameters
    ----------
    candidates : pandas.DataFrame
        From :func:`propose_positions`.
    cutout_radius_deg : float
        Radius around a position that the mosaic must cover.
    minimum_sample_separation_arcmin : float
        Smallest distance between two chosen positions.
    parent_resolver : callable
        ``(ra, dec, radius) -> (mosaics, reason)``, as :func:`.mosaics.covering_mosaics`.

    Returns
    -------
    samples : list of dict
        The chosen candidates with ``sample_id``, ``parent`` (the mosaic) and a planned download.
    rejections : dict
        How often each reason ruled a candidate out.
    """
    selected: list[dict[str, Any]] = []
    used_parents: set[str] = set()
    rejections: Counter[str] = Counter()
    groups = list(candidates.groupby(["anchor_id", "slot"], sort=False))
    for _, rows in groups:
        for candidate in rows.sort_values("candidate_rank").to_dict("records"):
            ra, dec = float(candidate["ra"]), float(candidate["dec"])
            chosen = [(float(row["ra"]), float(row["dec"])) for row in selected]
            if _nearest_arcmin(ra, dec, chosen) < float(minimum_sample_separation_arcmin):
                rejections["selected field would overlap"] += 1
                continue
            parents, error = parent_resolver(ra, dec, float(cutout_radius_deg))
            if not parents:
                rejections[error or "outside exact coverage"] += 1
                continue
            parent = next((p for p in parents if p["parent_id"] not in used_parents), None)
            if parent is None:
                rejections["parent mosaic already selected"] += 1
                continue
            used_parents.add(parent["parent_id"])
            selected.append({
                **{str(name): value for name, value in candidate.items()},
                "sample_id": len(selected),
                "parent": parent,
                "parent_id": parent["parent_id"],
                "status": "planned",
                "error": None,
            })
            break
        else:
            first = rows.iloc[0]
            rejections[f"no usable candidate for {first['anchor_id']}/{first['slot']}"] += 1
    if len(groups) != len(selected):
        rejections["unfilled sample slots"] += len(groups) - len(selected)
    return selected, dict(rejections)
