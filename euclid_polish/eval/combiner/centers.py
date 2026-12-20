"""Placement and widths of the RBF kernels: weighted K-means and separated K-means++ seeds."""

from __future__ import annotations

import numpy as np

DEFAULT_WITHIN_STAGE_MIN_SEPARATION = 0.35
CROSS_STAGE_MIN_SEPARATION = 0.1
MAX_MINIBATCH_RBF_SIGMA = 8.0


def _weighted_kmeans(rows: np.ndarray, sample_weight: np.ndarray,
                     n_clusters: int, *, seed: int, max_iter: int = 40,
                     tol: float = 1e-5,
                     existing_centers: np.ndarray | None = None,
                     min_separation: float = 0.0,
                     existing_min_separation: float | None = None,
                     ) -> np.ndarray:
    """Deterministic weighted Lloyd K-means with weighted K-means++ seeds.

    ``sample_weight`` affects both seed probability and centroid means.  This
    small NumPy implementation avoids making scikit-learn a runtime dependency
    of inference artifacts while preserving its standard weighted-K-means
    semantics.
    """
    points = np.asarray(rows, np.float64)
    weights = np.asarray(sample_weight, np.float64).reshape(-1)
    if points.ndim != 2 or len(points) != len(weights):
        raise ValueError("weighted K-means expects (N,D) rows and N weights")
    finite = np.all(np.isfinite(points), axis=1) & np.isfinite(weights)
    points = points[finite]
    weights = np.maximum(weights[finite], 0.0)
    if not len(points):
        return np.empty((0, rows.shape[1]), np.float64)
    if not np.any(weights > 0):
        weights = np.ones(len(points), np.float64)
    requested_k = min(max(1, int(n_clusters)), len(points))
    anchors = np.asarray(
        existing_centers if existing_centers is not None
        else np.empty((0, points.shape[1])), np.float64)
    if anchors.ndim != 2 or anchors.shape[1] != points.shape[1]:
        raise ValueError("existing weighted K-means centers have wrong shape")
    anchor_separation = (
        float(min_separation) if existing_min_separation is None
        else float(existing_min_separation))
    # Request extra candidates when a hard separation filter is active. This
    # lets K-means++ find a complete batch without accepting near-duplicates.
    separation_active = min_separation > 0 or anchor_separation > 0
    k = min(len(points), requested_k * 2 if separation_active else requested_k)
    rng = np.random.default_rng(seed)
    centers = np.empty((k, points.shape[1]), np.float64)
    chosen: list[int] = []
    def distance_matrix(left: np.ndarray, right: np.ndarray,
                        *, chunk_rows: int = 2048) -> np.ndarray:
        result = np.empty((len(left), len(right)), np.float64)
        for start in range(0, len(left), max(1, int(chunk_rows))):
            stop = min(len(left), start + max(1, int(chunk_rows)))
            delta = left[start:stop, None, :] - right[None, :, :]
            result[start:stop] = np.sum(delta * delta, axis=2)
        return result

    anchor_distance: np.ndarray | None = None
    if len(anchors):
        computed_anchor_distance = np.min(
            distance_matrix(points, anchors), axis=1)
        anchor_distance = computed_anchor_distance
        first_score = weights * computed_anchor_distance
    else:
        first_score = weights
    if float(first_score.sum()) <= 0:
        first_score = weights
    first = int(rng.choice(len(points), p=first_score / first_score.sum()))
    centers[0] = points[first]
    chosen.append(first)
    nearest = np.sum((points - centers[0]) ** 2, axis=1)
    if anchor_distance is not None:
        nearest = np.minimum(nearest, anchor_distance)
    for ci in range(1, k):
        score = weights * nearest
        score[chosen] = 0.0
        if float(score.sum()) > 0:
            pick = int(rng.choice(len(points), p=score / score.sum()))
        else:
            available = np.ones(len(points), bool)
            available[chosen] = False
            candidates = np.flatnonzero(available)
            pick = int(candidates[np.argmax(weights[candidates])])
        centers[ci] = points[pick]
        chosen.append(pick)
        nearest = np.minimum(
            nearest, np.sum((points - centers[ci]) ** 2, axis=1))

    for _ in range(max(1, int(max_iter))):
        distance = distance_matrix(points, centers)
        labels = np.argmin(distance, axis=1)
        updated = centers.copy()
        nearest = distance[np.arange(len(points)), labels]
        for ci in range(k):
            hit = labels == ci
            mass = float(weights[hit].sum())
            if mass > 0:
                updated[ci] = np.average(
                    points[hit], axis=0, weights=weights[hit])
            else:
                updated[ci] = points[int(np.argmax(weights * nearest))]
        shift = np.sqrt(np.sum((updated - centers) ** 2, axis=1)).max()
        centers = updated
        if float(shift) <= float(tol):
            break
    if not separation_active:
        return centers[:requested_k]
    distance = distance_matrix(points, centers)
    labels = np.argmin(distance, axis=1)
    mass = np.asarray(
        [weights[labels == ci].sum() for ci in range(len(centers))])
    accepted: list[np.ndarray] = []
    floor2 = float(max(0.0, min_separation)) ** 2
    anchor_floor2 = float(max(0.0, anchor_separation)) ** 2
    for ci in np.argsort(mass)[::-1]:
        candidate = centers[int(ci)]
        anchor_ok = (not len(anchors) or float(np.min(np.sum(
            (anchors - candidate[None, :]) ** 2, axis=1))) >= anchor_floor2)
        accepted_ok = (not accepted or float(np.min(np.sum(
            (np.asarray(accepted) - candidate[None, :]) ** 2,
            axis=1))) >= floor2)
        if anchor_ok and accepted_ok:
            accepted.append(candidate)
            if len(accepted) >= requested_k:
                break
    return np.asarray(accepted, np.float64).reshape(-1, points.shape[1])


def _rbf_sigma_from_centers(centers: np.ndarray) -> float:
    centers = np.asarray(centers, np.float64)
    if len(centers) <= 1:
        return 1.0
    separation = np.sqrt(np.sum(
        (centers[:, None, :] - centers[None, :, :]) ** 2, axis=2))
    np.fill_diagonal(separation, np.inf)
    nearest = np.min(separation, axis=1)
    positive = nearest[np.isfinite(nearest) & (nearest > 1e-8)]
    return max(0.5, float(np.median(positive)) * 1.25
               if len(positive) else 1.0)


def _local_capped_rbf_sigmas(centers: np.ndarray, *,
                             maximum: float = MAX_MINIBATCH_RBF_SIGMA,
                             chunk_rows: int = 256) -> np.ndarray:
    """Local center widths with an explicit normalized support ceiling."""
    points = np.asarray(centers, np.float64)
    if len(points) <= 1:
        return np.ones(len(points), np.float64)
    nearest = np.full(len(points), np.inf, np.float64)
    norms = np.sum(points * points, axis=1)
    chunk = max(1, int(chunk_rows))
    for start in range(0, len(points), chunk):
        stop = min(len(points), start + chunk)
        distance2 = (
            norms[start:stop, None] + norms[None, :]
            - 2.0 * points[start:stop] @ points.T
        )
        np.maximum(distance2, 0.0, out=distance2)
        rows = np.arange(stop - start)
        distance2[rows, start + rows] = np.inf
        nearest[start:stop] = np.sqrt(np.min(distance2, axis=1))
    return np.clip(0.75 * nearest, 0.5, float(maximum))


def _weighted_separated_center_indices(
    points: np.ndarray,
    sample_weight: np.ndarray,
    n_centers: int,
    *,
    min_separation: float,
    existing_centers: np.ndarray | None = None,
    existing_min_separation: float | None = None,
    seed: int,
) -> np.ndarray:
    """Weighted K-means++ candidates with stage-aware separation floors."""
    values = np.asarray(points, np.float64)
    weights = np.maximum(np.asarray(sample_weight, np.float64).reshape(-1), 0.0)
    if values.ndim != 2 or len(values) != len(weights):
        raise ValueError("separated centers expect (N,D) points and N weights")
    if not len(values) or int(n_centers) <= 0:
        return np.empty((0,), np.int64)
    if not np.any(weights > 0):
        weights = np.ones(len(values), np.float64)
    rng = np.random.default_rng(int(seed))
    anchors = (np.asarray(existing_centers, np.float64)
               if existing_centers is not None
               else np.empty((0, values.shape[1]), np.float64))
    if anchors.ndim != 2 or anchors.shape[1] != values.shape[1]:
        raise ValueError("existing separated centers have wrong shape")
    selected: list[int] = []
    available = np.ones(len(values), bool)
    if len(anchors):
        anchor_distance2 = np.full(len(values), np.inf, np.float64)
        for anchor in anchors:
            delta = values - anchor
            anchor_distance2 = np.minimum(
                anchor_distance2, np.sum(delta * delta, axis=1))
    else:
        anchor_distance2 = np.full(len(values), np.inf, np.float64)
    selected_distance2 = np.full(len(values), np.inf, np.float64)
    floor2 = float(max(0.0, min_separation)) ** 2
    anchor_floor2 = float(max(
        0.0,
        min_separation if existing_min_separation is None
        else existing_min_separation,
    )) ** 2
    nearest2 = np.minimum(anchor_distance2, selected_distance2)
    score = (weights * np.maximum(nearest2, 1e-12)
             if len(anchors) else weights.copy())
    for _ in range(min(int(n_centers), len(values))):
        eligible = available & (anchor_distance2 >= anchor_floor2)
        if selected:
            eligible &= selected_distance2 >= floor2
        score = np.where(eligible, score, 0.0)
        mass = float(np.sum(score))
        if mass <= 0.0:
            break
        picked = int(rng.choice(len(values), p=score / mass))
        selected.append(picked)
        available[picked] = False
        delta = values - values[picked]
        distance2 = np.sum(delta * delta, axis=1)
        selected_distance2 = np.minimum(selected_distance2, distance2)
        nearest2 = np.minimum(anchor_distance2, selected_distance2)
        score = weights * np.maximum(nearest2, 1e-12)
    return np.asarray(selected, np.int64)
