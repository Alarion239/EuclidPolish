"""The stars of a scene as a list, next to the plane that holds their light."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StarPoints:
    """Positions and fluxes of stars, one entry per star.

    A star at its exact position covers a patch of the star plane, so the plane alone does not say where the
    stars are.

    Parameters
    ----------
    row, column : ndarray, shape (N,)
        Positions in HR pixels, with whole numbers at pixel centers.
    flux_e : ndarray, shape (N, C), electrons
        Total flux in every band.
    """

    row: np.ndarray
    column: np.ndarray
    flux_e: np.ndarray

    def __post_init__(self) -> None:
        rows, columns, fluxes = np.shape(self.row), np.shape(self.column), np.shape(self.flux_e)
        if len(rows) != 1 or columns != rows or len(fluxes) != 2 or fluxes[0] != rows[0]:
            raise ValueError("star points need rows and columns of one length N and fluxes of shape (N, C), "
                             f"got {rows}, {columns} and {fluxes}")

    @classmethod
    def of_plane(cls, plane: np.ndarray) -> StarPoints:
        """The stars of a plane, shape ``(H, W, C)``, on which every star fills one pixel."""
        rows, columns = np.nonzero(np.any(plane != 0.0, axis=-1))
        return cls(rows, columns, plane[rows, columns])
