"""What every kind of tile has to offer: its list of tiles and the files of each."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.photometry import adu_per_s_to_electrons_factor, header_magzero
from euclid_polish_lab.eval.real_tiles import headers, tile_entry


class TileSource(ABC):
    """One kind of tile of the real sky.

    Attributes
    ----------
    id : str
        First part of a tile's reference (``nexus`` in ``nexus/f200w-0040``).
    label, description : str
        What people read.
    """

    id: ClassVar[str]
    label: ClassVar[str]
    description: ClassVar[str]

    @abstractmethod
    def stamp(self) -> tuple:
        """What :meth:`entries` reads, as a cheap on-disk stamp (tens of ``stat`` calls).

        It covers manifests and the tile directories, whose times move when a file is added or
        atomically rewritten; pixels and headers are never read.
        """

    @abstractmethod
    def entries(self) -> list[tile_entry.TileEntry]:
        """Every tile, without pixels; an unreadable store raises."""

    @abstractmethod
    def load(self, entry: tile_entry.TileEntry) -> tuple[np.ndarray, fits.Header | None]:
        """The pixels ``(H, W, C)`` in electrons and the header of a tile."""

    @abstractmethod
    def lr_path(self, entry: tile_entry.TileEntry) -> Path | None:
        """The FITS file that holds the tile's image, whether it exists or not."""

    def lr_header(self, entry: tile_entry.TileEntry) -> fits.Header | None:
        """The sky coordinates of the tile's pixel grid; a source that can read them alone overrides this."""
        return headers.wcs_only_header(self.load(entry)[1])

    def jwst_planes(self, entry: tile_entry.TileEntry) -> list[dict[str, Any]]:
        """JWST images of the same sky on their own grids: ``[{band, data (H, W), header, unit}]``."""
        return []

    def own_directory(self, entry: tile_entry.TileEntry) -> Path | None:
        """The directory that this tile alone fills, if it has one."""
        return None

    def to_dict(self) -> dict[str, str]:
        return {"label": self.label, "description": self.description}


def vis_in_electrons(cube: np.ndarray, header: fits.Header, ref: str) -> np.ndarray:
    """An archive VIS image (ADU/s) in electrons over the VIS stack, by the zeropoint in its header."""
    try:
        magzero = header_magzero(header, source=f"VIS image of {ref}")
    except ValueError as exc:
        raise tile_entry.RealTileError(415, str(exc)) from exc
    return cube * adu_per_s_to_electrons_factor(magzero, Config.get_band("VIS"))


def jwst_plane(path: Path, band: str) -> dict[str, Any]:
    """One JWST image as :meth:`TileSource.jwst_planes` lists it."""
    data, header = headers.fits_cube(path)
    return {"band": band, "data": data[..., 0], "header": header, "unit": "MJy/sr"}
