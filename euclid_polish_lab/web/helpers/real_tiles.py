"""Real-sky tiles under the console's name.

:mod:`euclid_polish_lab.eval.real_tiles` lists, loads and describes them.
``scripts/build_real_equivariance_tiles.py`` and analysis scripts outside the
package import these names from here.
"""

from euclid_polish_lab.eval.real_tiles.cached_tiles import TILE_SIDE, real_tile_id, tiles_root
from euclid_polish_lab.eval.real_tiles.listing import (
    get_entry,
    get_tile,
    jwst_planes,
    list_entries,
    lr_header,
)
from euclid_polish_lab.eval.real_tiles.tile_entry import BAND_NAMES, RealTile, RealTileError, TileEntry
from euclid_polish_lab.eval.real_tiles.tile_results import load_output, tile_outputs
from euclid_polish_lab.web.helpers.tile_download import cache_tile

__all__ = [
    "BAND_NAMES",
    "TILE_SIDE",
    "RealTile",
    "RealTileError",
    "TileEntry",
    "cache_tile",
    "get_entry",
    "get_tile",
    "jwst_planes",
    "list_entries",
    "load_output",
    "lr_header",
    "real_tile_id",
    "tile_outputs",
    "tiles_root",
]
