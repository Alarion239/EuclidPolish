"""Anchors that cover the Q1 deep fields evenly, found from the positions of saved stars.

The stars only show which parts of the sky were observed. They are collapsed into cells of equal solid angle,
so that a dense star field does not get more anchors than a sparse one of the same size.
"""

from __future__ import annotations

import csv
import math
import os
from collections import Counter
from collections.abc import Mapping

import numpy as np
import pandas as pd

from euclid_polish_lab.catalog.sky_fields.sphere import angles_from_unit, separations_deg, unit_vectors

# The order of Q1_FIELDS is part of the result: each field seeds its clustering with its place in the list.
from euclid_polish_lab.sky.observation.q1_fields import Q1_FIELDS

__all__ = [
    "allocate_clusters", "assign_q1_fields", "build_anchors", "equal_area_cells", "read_star_positions",
]

_SPHERE_AREA_DEG2 = 4.0 * math.pi * (180.0 / math.pi) ** 2
#: Decides between fields with equal cell counts; the highest wins.
_TIE_RANK = {"EDF-F": 2, "EDF-N": 1, "EDF-S": 0}


def read_star_positions(stars_csv: str | os.PathLike[str]) -> pd.DataFrame:
    """The distinct, finite ``ra`` and ``dec`` of a star catalog; ValueError if there are none."""
    # A dict keeps the order of the file.
    positions: dict[tuple[float, float], None] = {}
    with open(stars_csv, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                ra = float(row["ra"]) % 360.0
                dec = float(row["dec"])
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(ra) and np.isfinite(dec) and -90.0 <= dec <= 90.0:
                positions[(ra, dec)] = None
    if not positions:
        raise ValueError(f"No finite star coordinates in {stars_csv}")
    return pd.DataFrame({"ra": [ra for ra, _ in positions], "dec": [dec for _, dec in positions]})


def assign_q1_fields(stars: pd.DataFrame) -> pd.DataFrame:
    """The stars inside a Q1 deep field, with its name in the column ``field``."""
    ra = stars["ra"].to_numpy(dtype=np.float64)
    dec = stars["dec"].to_numpy(dtype=np.float64)
    distance = np.full(len(stars), np.inf, dtype=np.float64)
    labels = np.full(len(stars), "", dtype=object)
    for field in Q1_FIELDS:
        candidate = separations_deg(field.ra, field.dec, ra, dec)
        use = (candidate < distance) & (candidate <= field.radius_deg)
        labels[use] = field.name
        distance[use] = candidate[use]
    keep = labels != ""
    if not np.any(keep):
        raise ValueError("Star catalog has no support in the Q1 deep fields")
    return stars.loc[keep].reset_index(drop=True).assign(field=labels[keep])


def equal_area_cells(stars: pd.DataFrame, *, cell_area_deg2: float) -> pd.DataFrame:
    """Collapse stars into the cells of a grid that is uniform in RA and ``sin(dec)``.

    Returns
    -------
    pandas.DataFrame
        One row per occupied cell: ``field``, the mean ``ra`` and ``dec`` of its stars, and ``star_count``.
    """
    if not np.isfinite(cell_area_deg2) or cell_area_deg2 <= 0.0:
        raise ValueError("cell_area_deg2 must be finite and positive")
    n_total = max(8, int(round(_SPHERE_AREA_DEG2 / float(cell_area_deg2))))
    n_lat = max(2, int(round(math.sqrt(n_total / 2.0))))
    n_lon = 2 * n_lat
    ra = stars["ra"].to_numpy(dtype=np.float64) % 360.0
    dec = stars["dec"].to_numpy(dtype=np.float64)
    lon_bin = np.minimum(n_lon - 1, np.floor(ra / 360.0 * n_lon).astype(int))
    equal_area_y = (np.sin(np.deg2rad(dec)) + 1.0) / 2.0
    lat_bin = np.minimum(n_lat - 1, np.floor(equal_area_y * n_lat).astype(int))
    members: dict[tuple[str, int, int], list[int]] = {}
    for index, (field, iy, ix) in enumerate(zip(stars["field"], lat_bin, lon_bin, strict=True)):
        members.setdefault((str(field), int(iy), int(ix)), []).append(index)
    vectors = unit_vectors(ra, dec)
    cells = []
    for (field, _iy, _ix), indices in sorted(members.items()):
        vector = np.mean(vectors[indices], axis=0)
        vector /= np.linalg.norm(vector)
        cell_ra, cell_dec = angles_from_unit(vector[None, :])
        cells.append({"field": field, "ra": float(cell_ra[0]), "dec": float(cell_dec[0]),
                      "star_count": len(indices)})
    return pd.DataFrame(cells)


def _first_centers(vectors: np.ndarray, n_clusters: int, rng: np.random.Generator) -> list[int]:
    """Indices of the starting centers: K-means++ with the squared chord length as distance."""
    count = len(vectors)
    chosen = [int(rng.integers(0, count))]
    closest = np.maximum(0.0, 2.0 - 2.0 * (vectors @ vectors[chosen[0]]))
    while len(chosen) < n_clusters:
        weights = closest.copy()
        weights[chosen] = 0.0
        total = float(weights.sum())
        if total <= 0.0:
            candidate = next(i for i in range(count) if i not in chosen)
        else:
            candidate = int(rng.choice(count, p=weights / total))
        chosen.append(candidate)
        distance = np.maximum(0.0, 2.0 - 2.0 * (vectors @ vectors[candidate]))
        closest = np.minimum(closest, distance)
    return chosen


def _spherical_kmeans(
    vectors: np.ndarray, n_clusters: int, *, seed: int, max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """``(centers, labels)`` of K-means on unit vectors. One seed always gives the same clusters."""
    if not 1 <= n_clusters <= len(vectors):
        raise ValueError(f"n_clusters must be in [1, {len(vectors)}]")
    centers = vectors[_first_centers(vectors, n_clusters, np.random.default_rng(seed))].copy()
    labels = np.full(len(vectors), -1, dtype=np.int64)
    for _ in range(max_iter):
        updated_labels = np.argmax(vectors @ centers.T, axis=1)
        if np.array_equal(updated_labels, labels):
            break
        labels = updated_labels
        for cluster in range(n_clusters):
            members = vectors[labels == cluster]
            if not len(members):
                nearest_dot = np.max(vectors @ centers.T, axis=1)
                centers[cluster] = vectors[int(np.argmin(nearest_dot))]
                continue
            center = np.mean(members, axis=0)
            norm = float(np.linalg.norm(center))
            centers[cluster] = center / norm if norm > 0.0 else members[0]
    return centers, labels


def allocate_clusters(counts: Mapping[str, int], total: int) -> dict[str, int]:
    """Share ``total`` clusters between fields in proportion to their cells, with at least one each."""
    nonempty = {name: int(count) for name, count in counts.items() if count > 0}
    if total < len(nonempty):
        raise ValueError("n_clusters must cover every non-empty Q1 field")
    allocation = dict.fromkeys(nonempty, 1)
    remaining = int(total) - len(nonempty)
    weight_total = sum(nonempty.values())
    quotas = {name: remaining * count / weight_total for name, count in nonempty.items()}
    for name, quota in quotas.items():
        allocation[name] += min(nonempty[name] - 1, int(math.floor(quota)))

    def priority(name: str) -> tuple[float, int, int, str]:
        return quotas[name] - math.floor(quotas[name]), nonempty[name], _TIE_RANK.get(name, -1), name

    while sum(allocation.values()) < int(total):
        choices = [name for name in nonempty if allocation[name] < nonempty[name]]
        if not choices:
            break
        name = max(choices, key=priority)
        allocation[name] += 1
        quotas[name] = math.floor(quotas[name])
    if sum(allocation.values()) != int(total):
        raise ValueError("Requested more clusters than occupied support cells")
    return allocation


def _field_anchors(field: str, cells: pd.DataFrame, n_clusters: int, *, seed: int) -> list[dict[str, object]]:
    """The anchors of one field: the cell closest to the center of each cluster."""
    ra, dec = cells["ra"].to_numpy(), cells["dec"].to_numpy()
    star_count = cells["star_count"].to_numpy()
    vectors = unit_vectors(ra, dec)
    centers, labels = _spherical_kmeans(vectors, n_clusters, seed=seed)
    anchors = []
    for index in range(n_clusters):
        members = np.flatnonzero(labels == index)
        medoid = int(members[int(np.argmax(vectors[members] @ centers[index]))])
        anchors.append({
            "anchor_id": f"{field}-{index:03d}",
            "field": field,
            "ra": float(ra[medoid]),
            "dec": float(dec[medoid]),
            "support_cell_count": int(len(members)),
            "support_star_count": int(star_count[members].sum()),
        })
    return anchors


def build_anchors(
    stars_csv: str | os.PathLike[str], *, n_clusters: int, cell_area_deg2: float, seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Anchors spread over the sky that the stars of a catalog show to be observed.

    Parameters
    ----------
    stars_csv : path
        Catalog with the columns ``ra`` and ``dec`` in degrees.
    n_clusters : int
        Number of anchors in all fields together.
    cell_area_deg2 : float
        Solid angle of the cells that the stars are collapsed into.
    seed : int
        Seed of the clustering.

    Returns
    -------
    anchors : pandas.DataFrame
        ``anchor_id``, ``field``, ``ra``, ``dec`` and the cells and stars of each anchor.
    stars : pandas.DataFrame
        The stars inside the Q1 deep fields.
    """
    stars = assign_q1_fields(read_star_positions(stars_csv))
    cells = equal_area_cells(stars, cell_area_deg2=cell_area_deg2)
    allocation = allocate_clusters(Counter(str(value) for value in cells["field"]), int(n_clusters))
    anchors: list[dict[str, object]] = []
    occupied = [field.name for field in Q1_FIELDS if field.name in allocation]
    for place, field in enumerate(occupied, start=1):
        anchors += _field_anchors(field, cells[cells["field"] == field], allocation[field],
                                  seed=int(seed) + 104729 * place)
    return pd.DataFrame(anchors), stars
