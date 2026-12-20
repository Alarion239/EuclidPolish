"""One real tile: its identity, position and pixels."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.sky.observation.q1_fields import q1_field_for

SOURCES = ("nexus", "tile", "field", "archive", "eval", "poster", "pair")
SOURCE_INFO: dict[str, dict[str, str]] = {
    "nexus": {"label": "NEXUS × Euclid tiles",
              "description": "255² Euclid tiles covering the NEXUS F200W mosaic, with JWST."},
    "tile": {"label": "Cached 25.6″ tiles",
             "description": "Four-band Euclid tiles cached anywhere in Q1 from the atlas."},
    "field": {"label": "Legacy real fields",
              "description": "256″ real fields cut into 100 tiles (legacy inference)."},
    "archive": {"label": "Archive fields",
                "description": "220 multipoint 25.6″ archive samples (Synthetic–Real)."},
    "eval": {"label": "Evaluation objects",
             "description": "Real lens candidates and galaxies of the catalogue evaluation."},
    "poster": {"label": "Poster target",
               "description": "The 102.4″ poster galaxy LR."},
    "pair": {"label": "JWST × Euclid pairs",
             "description": "Downloaded JWST × Euclid comparison pairs."},
}
BAND_NAMES = tuple(Config.LR_INPUT_BAND_NAMES)

TILE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")


class RealTileError(Exception):
    """A real tile is unknown (404) or cannot serve what was asked (4xx)."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class TileEntry:
    """One real tile as listed (no pixels)."""

    source: str
    id: str
    label: str
    ra: float | None
    dec: float | None
    shape: tuple[int, int] | None = None
    pixscale: float = float(Config.VIS_PIXEL_SCALE_ARCSEC)
    bands: tuple[str, ...] = BAND_NAMES
    has_jwst: bool = False
    polygon: list[list[float]] | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def field(self) -> str | None:
        if self.ra is None or self.dec is None:
            return None
        return q1_field_for(self.ra, self.dec)

    @property
    def model_ready(self) -> bool:
        return tuple(self.bands) == BAND_NAMES

    @property
    def ref(self) -> str:
        return f"{self.source}/{self.id}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source, "id": self.id, "ref": self.ref, "label": self.label,
            "ra": self.ra, "dec": self.dec, "field": self.field,
            "shape": list(self.shape) if self.shape else None,
            "pixscale": self.pixscale, "bands": list(self.bands),
            "model_ready": self.model_ready,
            "tiers": ["lr"] + (["jwst"] if self.has_jwst else []),
            "has_jwst": self.has_jwst, "polygon": self.polygon,
            # ``legacy_outputs`` is served as the ``models`` rows (card, list,
            # viewer); repeating it per listed tile would double the payload.
            "extras": _jsonable({key: value for key, value in self.extras.items()
                                 if key != "legacy_outputs"}),
        }


@dataclass
class RealTile:
    """A real tile with its LR pixels."""

    entry: TileEntry
    lr_e: np.ndarray                     # (H, W, C) electrons, C = len(entry.bands)
    wcs_header: fits.Header | None

    @property
    def source(self) -> str:
        return self.entry.source

    @property
    def id(self) -> str:
        return self.entry.id

    @property
    def ra(self) -> float | None:
        return self.entry.ra

    @property
    def dec(self) -> float | None:
        return self.entry.dec

    @property
    def extras(self) -> dict[str, Any]:
        return self.entry.extras


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def check_source(source: str) -> str:
    if source not in SOURCES:
        raise RealTileError(404, f"unknown real-tile source {source!r}")
    return source


def check_id(identifier: str) -> str:
    if not TILE_ID.fullmatch(str(identifier or "")):
        raise RealTileError(404, f"bad real-tile id {identifier!r}")
    return str(identifier)
