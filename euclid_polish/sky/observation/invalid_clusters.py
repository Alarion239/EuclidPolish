"""Clusters of invalid detector pixels: their shapes, their places, and how they are put on a detector."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_STAMPS_PER_MIX = 512
_NEIGHBOURS_4 = ((0, 1), (1, 0), (0, -1), (-1, 0))
_NEIGHBOURS_8 = tuple((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0))


class _Stamps:
    """A fixed library of clusters of invalid pixels, drawn from a mixture of shapes.

    A shape is a connected cluster of detector pixels, grown by its four or eight neighbors, as cosmic rays
    are masked. A random entry of the library is a random draw from the mixture.
    """

    def __init__(self, shapes: list, seed: int) -> None:
        rng = np.random.default_rng(seed)
        weights = np.array([row[2] for row in shapes], dtype=np.float64)
        picks = rng.choice(len(shapes), size=_STAMPS_PER_MIX, p=weights / weights.sum())
        clusters = [self._cluster(int(shapes[i][0]), int(shapes[i][1]), rng) for i in picks]
        self.counts = np.array([len(c) for c in clusters], dtype=np.int32)
        self.offsets = np.zeros((_STAMPS_PER_MIX, int(self.counts.max()), 2), dtype=np.int32)
        for k, cells in enumerate(clusters):
            self.offsets[k, :len(cells)] = cells
        # The eight-neighbor ring around each cluster (where its halo lies).
        rings = [sorted({(y + a, x + b) for y, x in cells for a, b in _NEIGHBOURS_8} - set(cells))
                 for cells in clusters]
        self.ring_counts = np.array([len(r) for r in rings], dtype=np.int32)
        self.ring_offsets = np.zeros((_STAMPS_PER_MIX, int(self.ring_counts.max()), 2), dtype=np.int32)
        for k, cells in enumerate(rings):
            self.ring_offsets[k, :len(cells)] = cells

    @staticmethod
    def _cluster(cells: int, growth: int, rng: np.random.Generator) -> list:
        core = [(0, 0)]
        while len(core) < cells:
            y, x = core[int(rng.integers(len(core)))]
            dy, dx = _NEIGHBOURS_4[int(rng.integers(4))]
            if (y + dy, x + dx) not in core:
                core.append((y + dy, x + dx))
        grown = set(core)
        if growth:
            neighbours = _NEIGHBOURS_4 if growth == 1 else _NEIGHBOURS_8
            grown |= {(y + a, x + b) for y, x in core for a, b in neighbours}
        return sorted(grown)


@dataclass(frozen=True)
class _Clusters:
    """Library indices and detector positions of drawn clusters."""

    index: np.ndarray
    y: np.ndarray
    x: np.ndarray

    def kept(self, keep: np.ndarray) -> _Clusters:
        return _Clusters(self.index[keep], self.y[keep], self.x[keep])

    def joined(self, other: _Clusters) -> _Clusters:
        return _Clusters(np.concatenate([self.index, other.index]),
                         np.concatenate([self.y, other.y]),
                         np.concatenate([self.x, other.x]))


def _draw_clusters(side: int, density: float, rng: np.random.Generator) -> _Clusters:
    count = int(rng.poisson(density * side * side))
    return _Clusters(rng.integers(_STAMPS_PER_MIX, size=count),
                     rng.integers(side, size=count), rng.integers(side, size=count))


def _stamp(det: np.ndarray, stamps: _Stamps, clusters: _Clusters, bits: np.uint8) -> None:
    """Set ``bits`` in ``det`` on every pixel of ``clusters``."""
    if clusters.index.size == 0:
        return
    side = det.shape[0]
    offsets = stamps.offsets[clusters.index]
    ys = clusters.y[:, None] + offsets[..., 0]
    xs = clusters.x[:, None] + offsets[..., 1]
    ok = ((np.arange(offsets.shape[1])[None, :] < stamps.counts[clusters.index][:, None])
          & (ys >= 0) & (ys < side) & (xs >= 0) & (xs < side))
    det[ys[ok], xs[ok]] |= bits


def _stamp_light(light: np.ndarray, stamps: _Stamps, clusters: _Clusters,
                 amplitude: np.ndarray, *, ring: bool) -> None:
    """Add the amplitude of each cluster to its pixels, or with ``ring`` to the pixels around it."""
    if clusters.index.size == 0:
        return
    side = light.shape[0]
    table, counts = ((stamps.ring_offsets, stamps.ring_counts) if ring
                     else (stamps.offsets, stamps.counts))
    offsets = table[clusters.index]
    ys = clusters.y[:, None] + offsets[..., 0]
    xs = clusters.x[:, None] + offsets[..., 1]
    ok = ((np.arange(offsets.shape[1])[None, :] < counts[clusters.index][:, None])
          & (ys >= 0) & (ys < side) & (xs >= 0) & (xs < side))
    values = np.broadcast_to(np.asarray(amplitude, dtype=np.float32)[:, None], ok.shape)
    np.add.at(light, (ys[ok], xs[ok]), values[ok])


def _stamp_one_neighbour(light: np.ndarray, stamps: _Stamps, clusters: _Clusters,
                         amplitude: np.ndarray, rng: np.random.Generator) -> None:
    """Add the amplitude of each cluster to one random pixel of the ring around it."""
    if clusters.index.size == 0:
        return
    side = light.shape[0]
    pick = (rng.random(clusters.index.size) * stamps.ring_counts[clusters.index]).astype(np.intp)
    offsets = stamps.ring_offsets[clusters.index, pick]
    ys = clusters.y + offsets[:, 0]
    xs = clusters.x + offsets[:, 1]
    ok = (ys >= 0) & (ys < side) & (xs >= 0) & (xs < side)
    np.add.at(light, (ys[ok], xs[ok]), np.asarray(amplitude, dtype=np.float32)[ok])
