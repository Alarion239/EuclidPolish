"""Clusters of invalid detector pixels: their shapes, their places, and how they are put on a detector."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_Cell = tuple[int, int]

_LIBRARY_SIZE = 512
_NEIGHBOURS_4 = ((0, 1), (1, 0), (0, -1), (-1, 0))
_NEIGHBOURS_8 = tuple((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0))


@dataclass(frozen=True)
class Clusters:
    """Entries of a :class:`ClusterLibrary` at detector positions."""

    index: np.ndarray
    y: np.ndarray
    x: np.ndarray

    @classmethod
    def draw(cls, side: int, density: float, rng: np.random.Generator) -> Clusters:
        """Draw clusters at ``density`` per pixel on ``side`` x ``side`` pixels."""
        count = int(rng.poisson(density * side * side))
        return cls(rng.integers(_LIBRARY_SIZE, size=count),
                   rng.integers(side, size=count), rng.integers(side, size=count))

    def __len__(self) -> int:
        return self.index.size

    def kept(self, keep: np.ndarray) -> Clusters:
        """The clusters where ``keep`` is true."""
        return Clusters(self.index[keep], self.y[keep], self.x[keep])

    def joined(self, other: Clusters) -> Clusters:
        """These clusters, then those of ``other``."""
        return Clusters(np.concatenate([self.index, other.index]),
                        np.concatenate([self.y, other.y]),
                        np.concatenate([self.x, other.x]))


@dataclass(frozen=True)
class _Cells:
    """Pixels of every library entry relative to its place, padded to the same length."""

    counts: np.ndarray
    offsets: np.ndarray

    @classmethod
    def of(cls, entries: Sequence[Sequence[_Cell]]) -> _Cells:
        counts = np.array([len(cells) for cells in entries], dtype=np.int32)
        offsets = np.zeros((len(entries), int(counts.max()), 2), dtype=np.int32)
        for k, cells in enumerate(entries):
            offsets[k, :len(cells)] = cells
        return cls(counts, offsets)

    def on_detector(self, clusters: Clusters, side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Row, column and cluster number of every pixel of ``clusters`` that is on the detector."""
        offsets = self.offsets[clusters.index]
        ys = clusters.y[:, None] + offsets[..., 0]
        xs = clusters.x[:, None] + offsets[..., 1]
        used = np.arange(offsets.shape[1])[None, :] < self.counts[clusters.index][:, None]
        on = used & _inside(ys, xs, side)
        return ys[on], xs[on], np.nonzero(on)[0]


def _inside(ys: np.ndarray, xs: np.ndarray, side: int) -> np.ndarray:
    return (ys >= 0) & (ys < side) & (xs >= 0) & (xs < side)


class ClusterLibrary:
    """A fixed library of clusters of invalid pixels, drawn from a mixture of shapes.

    A shape is a connected cluster of detector pixels, grown by its four or eight neighbors, as cosmic rays
    are masked. A random entry of the library is a random draw from the mixture.

    Parameters
    ----------
    shapes : sequence of (int, int, float)
        Number of pixels before growth, growth (0, 1 for four neighbors, 2 for eight) and weight.
    seed : int
        Seed of the library.
    """

    def __init__(self, shapes: Sequence[Sequence[float]], seed: int) -> None:
        rng = np.random.default_rng(seed)
        weights = np.array([row[2] for row in shapes], dtype=np.float64)
        picks = rng.choice(len(shapes), size=_LIBRARY_SIZE, p=weights / weights.sum())
        clusters = [_grown_cluster(int(shapes[i][0]), int(shapes[i][1]), rng) for i in picks]
        self._cells = _Cells.of(clusters)
        self._ring = _Cells.of([_ring_around(cells) for cells in clusters])

    def mark(self, mask: np.ndarray, clusters: Clusters, bits: np.uint8) -> None:
        """Set ``bits`` in ``mask`` on every pixel of ``clusters``."""
        ys, xs, _ = self._cells.on_detector(clusters, mask.shape[0])
        mask[ys, xs] |= bits

    def add_light(self, plane: np.ndarray, clusters: Clusters, amplitude: np.ndarray) -> None:
        """Add the amplitude of each cluster to its pixels."""
        self._add(plane, self._cells, clusters, amplitude)

    def add_light_around(self, plane: np.ndarray, clusters: Clusters, amplitude: np.ndarray) -> None:
        """Add the amplitude of each cluster to the pixels next to it."""
        self._add(plane, self._ring, clusters, amplitude)

    def add_light_beside(self, plane: np.ndarray, clusters: Clusters, amplitude: np.ndarray,
                         rng: np.random.Generator) -> None:
        """Add the amplitude of each cluster to one random pixel next to it."""
        pick = (rng.random(len(clusters)) * self._ring.counts[clusters.index]).astype(np.intp)
        offsets = self._ring.offsets[clusters.index, pick]
        ys, xs = clusters.y + offsets[:, 0], clusters.x + offsets[:, 1]
        on = _inside(ys, xs, plane.shape[0])
        np.add.at(plane, (ys[on], xs[on]), amplitude[on])

    @staticmethod
    def _add(plane: np.ndarray, cells: _Cells, clusters: Clusters, amplitude: np.ndarray) -> None:
        ys, xs, number = cells.on_detector(clusters, plane.shape[0])
        np.add.at(plane, (ys, xs), amplitude[number])


def _grown_cluster(cells: int, growth: int, rng: np.random.Generator) -> list[_Cell]:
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


def _ring_around(cells: Sequence[_Cell]) -> list[_Cell]:
    """The pixels that touch ``cells`` at a side or a corner."""
    return sorted({(y + a, x + b) for y, x in cells for a, b in _NEIGHBOURS_8} - set(cells))
