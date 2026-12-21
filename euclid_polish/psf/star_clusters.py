"""Grouping stars by their place on the sky, so that each group gives the PSF of one region of the field."""

from __future__ import annotations

import csv
import math
import os

import numpy as np
from sklearn.cluster import KMeans

__all__ = ["PSF_MIN_STARS_PER_CLUSTER", "PSF_STARS_PER_CLUSTER", "cluster_star_indices",
           "load_star_positions"]

#: Stars stacked into one regional kernel. Elastic warps supply PSF diversity, so few regions with low
#: stacking noise are better than many noisy ones.
PSF_STARS_PER_CLUSTER = 400
#: Fewest stars of a region; a smaller one merges into its nearest neighbor.
PSF_MIN_STARS_PER_CLUSTER = 200


def load_star_positions(stars_csv: str) -> dict[int, tuple[float, float]]:
    """Map star ``id`` to ``(ra, dec)`` in degrees, read from a catalog CSV.

    Rows without a readable id, ra or dec are left out. A missing file gives an empty dict.
    """
    if not os.path.isfile(stars_csv):
        return {}
    positions: dict[int, tuple[float, float]] = {}
    with open(stars_csv) as fh:
        for row in csv.DictReader(fh):
            try:
                positions[int(row["id"])] = (float(row["ra"]), float(row["dec"]))
            except (KeyError, ValueError, TypeError):
                continue
    return positions


def _merge_small_clusters(
    clusters: list[list[int]], coord_by_idx: dict[int, np.ndarray], min_stars: int,
) -> list[list[int]]:
    """Merge clusters below ``min_stars`` into their nearest neighbor (by centroid), the smallest first."""
    clusters = [list(c) for c in clusters]

    def centroid(c: list[int]) -> np.ndarray:
        return np.mean([coord_by_idx[i] for i in c], axis=0)

    while len(clusters) > 1:
        sizes = [len(c) for c in clusters]
        smallest = int(np.argmin(sizes))
        if sizes[smallest] >= min_stars:
            break
        center = centroid(clusters[smallest])
        distances = {j: float(np.sum((centroid(c) - center) ** 2))
                     for j, c in enumerate(clusters) if j != smallest}
        nearest = min(distances, key=distances.__getitem__)
        clusters[nearest].extend(clusters[smallest])
        del clusters[smallest]
    return clusters


def cluster_star_indices(
    ids: list[int],
    positions: dict[int, tuple[float, float]],
    stars_per_psf: int,
    *,
    min_stars: int = PSF_MIN_STARS_PER_CLUSTER,
) -> list[list[int]]:
    """Group stars into regions of about ``stars_per_psf`` stars.

    K-Means++ on the sky positions, with RA scaled by cos(dec) so that distances are angular separations,
    makes ``max(1, round(n / stars_per_psf))`` clusters. A cluster below ``min_stars`` is then merged into
    its nearest neighbor, since a PSF from too few stars is noisy.

    Parameters
    ----------
    ids : list of int
        Star ids.
    positions : dict
        ``(ra, dec)`` in degrees of each star id. Stars that are missing here are dropped.
    stars_per_psf : int
        Average number of stars in a cluster.
    min_stars : int
        Fewest stars in a cluster.

    Returns
    -------
    list of list of int
        The clusters, as indices into ``ids``. With fewer than ``stars_per_psf`` positioned stars it is
        one cluster of every index, also of the stars without a position.
    """
    keep = [i for i, star in enumerate(ids) if star in positions]
    if len(keep) < max(1, int(stars_per_psf)):
        return [list(range(len(ids)))]

    radec = np.asarray([positions[ids[i]] for i in keep], dtype=np.float64)
    dec0 = float(np.mean(radec[:, 1]))
    scaled = np.column_stack([radec[:, 0] * math.cos(math.radians(dec0)), radec[:, 1]])
    k = max(1, round(len(keep) / float(stars_per_psf)))
    if k == 1:
        return [keep]
    labels = KMeans(
        n_clusters=k, init="k-means++",
        n_init=10,  # pyright: ignore[reportArgumentType]  # sklearn's default is "auto", so str is inferred
        random_state=0,
    ).fit_predict(scaled)
    clusters: list[list[int]] = [[] for _ in range(k)]
    for index, label in zip(keep, labels, strict=True):
        clusters[int(label)].append(index)
    coord_by_idx = dict(zip(keep, scaled, strict=True))
    return _merge_small_clusters([c for c in clusters if c], coord_by_idx, int(min_stars))
