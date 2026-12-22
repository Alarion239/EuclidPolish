"""Test 4 — holes in bright cores on real sky: Sky › Compare's real-tile
metrics (:mod:`euclid_polish_lab.eval.real_metrics`) on the tiles of two
saved experiment records — 13 NEXUS galaxy tiles and the poster galaxy — run
in memory from the SR cache (no record, output store or member cache written).

A hole is an SR pixel below half the LR flux per SR pixel inside the tile's
brightest 1 % of LR pixels; the headline is the mean over bands and tiles of
the hole % (``real_metrics.aggregate``'s ``hole_pct_mean``).

The NEXUS tiles also have a JWST image, so the same count can be made on the
sky itself: JWST, on the SR grid, registered and scaled to the tile's Euclid
flux, held against the same half-of-LR threshold. That **floor** is what a
perfect network would be charged with (other filters, one color per tile and
JWST's noise included, so it is approximate); beside the raw value the report
gives the excess over it. It is read from the resolution cache and needs no
model. The poster galaxy has no JWST image.
"""
from __future__ import annotations

import functools
import os

import numpy as np
from scipy.ndimage import uniform_filter

from euclid_polish_lab.eval import jwst_resolution as jr
from euclid_polish_lab.eval import real_metrics
from euclid_polish_lab.eval.battery.common import (
    BANDS,
    RESOLUTION_CACHE,
    Battery,
    ModelInfo,
    experiment_tiles,
    real_tile_input,
    tile_key,
)
from euclid_polish_lab.eval.battery.resolution import cached_shifts
from euclid_polish_lab.eval.jwst_tiles import mosaic_cache_dir, mosaic_path

STAGE = "holes"
#: The Sky › Compare records whose tiles the test uses.
RECORDS = {"nexus": "20261028-134110-710beb.json", "poster": "20261028-134110-f0d0bb.json"}
POSTER = "poster/target_181255"
#: LR pixels of the local box over which JWST is scaled to the Euclid flux.
COLOR_BOX = 9
#: Fewer bright LR pixels with JWST under them than this give no floor.
MIN_FLOOR_PIXELS = 100


def jwst_floor(lr: np.ndarray, jwst: np.ndarray) -> dict | None:
    """``{hole_pct, n_bright_px}`` of JWST counted as if it were the SR image of
    one band, ``None`` where JWST does not cover enough of the bright pixels.

    ``lr`` is ``(H, W)`` and ``jwst`` ``(2H, 2W)`` on the SR grid with NaN
    outside its coverage. Bright pixels are those of
    :func:`~euclid_polish_lab.eval.real_metrics.tile_metrics`; JWST is divided
    by one color factor per tile, its flux over the Euclid flux around them.
    """
    lr = np.asarray(lr, np.float64)
    h, w = lr.shape
    finite = np.isfinite(lr)
    if not finite.any():
        return None
    bright = finite & (lr >= np.percentile(lr[finite], real_metrics.BRIGHT_PERCENTILE)) & (lr > 0)
    blocks = np.asarray(jwst, np.float64).reshape(h, 2, w, 2)
    covered = bright & np.isfinite(blocks).all(axis=(1, 3))
    if covered.sum() < MIN_FLOOR_PIXELS:
        return None
    sums = np.nansum(blocks, axis=(1, 3))
    color = (uniform_filter(sums, COLOR_BOX)[covered].sum()
             / uniform_filter(np.where(finite, lr, 0.0), COLOR_BOX)[covered].sum())
    if not color > 0:
        return None
    on_sr = np.ones((2, 2))
    mask = np.kron(covered, on_sr) > 0
    threshold = real_metrics.HOLE_FRACTION * np.kron(np.where(covered, lr, 0.0), on_sr)[mask] / 4.0
    holes = np.asarray(jwst, np.float64)[mask] / color < threshold
    return {"hole_pct": 100.0 * float(holes.mean()), "n_bright_px": int(covered.sum())}


@functools.cache
def _field_shift(band: str) -> tuple[float, float]:
    """The median registration shift of ``band`` over the cached NEXUS tiles."""
    dy, dx = np.median(cached_shifts(band), axis=0)
    return float(dy), float(dx)


def tile_floor(ref: str, band: str) -> dict | None:
    """:func:`jwst_floor` of one NEXUS tile from the resolution cache (read
    only); ``None`` when the tile is not cached in that band."""
    source, tile = ref.split("/", 1)
    if source != "nexus":
        return None
    lr_path = os.path.join(RESOLUTION_CACHE, f"{tile}.npz")
    jwst_path = os.path.join(mosaic_cache_dir(RESOLUTION_CACHE, band, mosaic_path(band)), f"{tile}.npz")
    if not (os.path.isfile(lr_path) and os.path.isfile(jwst_path)):
        return None
    with np.load(lr_path) as data:
        lr = data["lr"][..., BANDS.index(band)]
    with np.load(jwst_path) as data:
        jwst = data["jwst"]
    return jwst_floor(lr, jr.register(jwst.astype(np.float64), _field_shift(band)))


def excess_over_floor(per_tile: dict) -> dict:
    """The floor and the model's excess over it, weighted like the hole %: tiles
    by their bright pixels within a band, then the mean over the bands. Only the
    tiles and bands with a floor enter both."""
    floors, excesses, used = [], [], set()
    for band in BANDS:
        weight = floor_sum = excess_sum = 0.0
        for ref, tile in per_tile.items():
            model = (tile.get("per_band") or {}).get(band, {}).get("hole_pct")
            floor = None if model is None else tile_floor(ref, band)
            if floor is None:
                continue
            n = floor["n_bright_px"]
            weight += n
            floor_sum += n * floor["hole_pct"]
            excess_sum += n * (model - floor["hole_pct"])
            used.add(ref)
        if weight:
            floors.append(floor_sum / weight)
            excesses.append(excess_sum / weight)
    return {"jwst_floor_pct": float(np.mean(floors)) if floors else None,
            "excess_pct": float(np.mean(excesses)) if excesses else None,
            "floor_tiles": len(used), "floor_bands": len(floors)}


def run(bt: Battery, info: ModelInfo) -> dict:
    def compute():
        out = {}
        for name, record in RECORDS.items():
            per_tile, items = {}, []
            for ref in experiment_tiles(record):
                lr, lr_input = real_tile_input(ref)
                sr = bt.cache.get(info, tile_key(ref), lr_input)
                metrics = real_metrics.tile_metrics(lr, sr)
                items.append(metrics)
                per_tile[ref] = real_metrics.compact_metrics(metrics)
            out[name] = {"record": record, "tiles": per_tile, "summary": real_metrics.aggregate(items)}
        return out, None

    return bt.stage(info, STAGE, compute)


def figure_keys() -> set[str]:
    """The SR cache keys of the test's tiles (kept when the cache is pruned)."""
    return {tile_key(ref) for record in RECORDS.values() for ref in experiment_tiles(record)}


def summary(bt: Battery, infos: list[ModelInfo]) -> dict:
    out: dict = {"models": {}}
    for info in infos:
        res = bt.store.read(info, STAGE)
        if res is None:
            continue
        row = {}
        for name in RECORDS:
            s = res[name]["summary"]
            row[name] = {"hole_pct_mean": s["summary"].get("hole_pct_mean"), "n_tiles": s.get("n_tiles"),
                         "per_band": {b: v.get("hole_pct") for b, v in s["per_band"].items()},
                         "flux_ratio": {b: v.get("flux_ratio") for b, v in s["per_band"].items()}}
        row["nexus"].update(excess_over_floor(res["nexus"].get("tiles") or {}))
        out["models"][info.spec] = row
    return out
