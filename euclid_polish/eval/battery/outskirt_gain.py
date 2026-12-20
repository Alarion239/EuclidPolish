"""The real-sky half of the outskirt test: how much of a faint change of the input the output shows."""
from __future__ import annotations

import os

import numpy as np
import tensorflow as tf
from astropy.wcs import WCS
from scipy import ndimage

from euclid_polish.eval.battery.common import Battery, ModelInfo
from euclid_polish.eval.battery.outskirt_network import (
    KERNEL_HALF,
    TRIM,
    block_factors,
    fit_kernel,
    kernels,
    network,
)
from euclid_polish.eval.battery.outskirt_sources import MAG_EDGES, R_EDGES, catalogue, source_maps
from euclid_polish.eval.jwst_tiles import nexus_entries
from euclid_polish.eval.real_tiles import listing

GRAD_EVERY = 10
GAIN_LO, GAIN_HI = 40, 215
CLASSES = ("hole", "star core", "star wing", "galaxy core", "galaxy body", "galaxy outskirts",
           "faint-source halo", "background")


def _inner(v: np.ndarray) -> np.ndarray:
    """A valid-grid per-pixel vector (235²) cut to the gain profile's interior."""
    sl = (slice(GAIN_LO - TRIM, GAIN_HI - TRIM),) * 2
    return v.reshape(235, 235)[sl].ravel()


def tile_features(lr: np.ndarray, a: np.ndarray, header: str, cat: dict) -> dict[str, np.ndarray]:
    """Flat per-pixel records of one tile (all 4 bands): class, r / r_Kron,
    host magnitude, hole, LR and A − LR."""
    lrv = lr[TRIM:-TRIM, TRIM:-TRIM]
    shape = lrv.shape[:2]
    best, dist, star, mag = source_maps(cat, header, shape)
    hole = (lrv == 0) | ~np.isfinite(lrv)
    cls = np.full(shape, CLASSES.index("background"), np.int8)
    covered = best < 2.5
    cls[covered & ~star & (best >= 1.5)] = CLASSES.index("galaxy outskirts")
    cls[covered & ~star & (best < 1.5)] = CLASSES.index("galaxy body")
    cls[covered & ~star & (best < 0.5)] = CLASSES.index("galaxy core")
    cls[covered & star] = CLASSES.index("star wing")
    cls[covered & star & (dist < 2.5)] = CLASSES.index("star core")
    cls[(best >= 2.5) & (best < 4)] = CLASSES.index("faint-source halo")
    out = {"diff": (a - lrv).reshape(-1, 4), "lr": lrv.reshape(-1, 4), "hole": hole.reshape(-1, 4)}
    for k, v in (("cls", cls), ("rnorm", np.minimum(best, 9.0)), ("mag", mag)):
        out[k] = np.repeat(v.reshape(-1, 1), 4, 1)
    out["cls"] = np.where(out["hole"], CLASSES.index("hole"), out["cls"])
    return out


def gain_tiles(limit: int | None = None) -> list:
    entries = nexus_entries()
    return [entries[i] for i in np.arange(0, len(entries), GRAD_EVERY)][:limit]


def run_gain(bt: Battery, info: ModelInfo) -> dict:
    """The model's real-sky gain profile (host m > 19.5 pooled, and per host
    magnitude bin); the gradient arrays live only while it is measured."""
    def compute():
        tiles = gain_tiles(bt.limits.grad_tiles)
        fwd, gain = network(bt, info)
        folder = bt.store.folder(info)
        os.makedirs(folder, exist_ok=True)
        g_path = os.path.join(folder, "gain_G.tmp.npy")
        G = np.lib.format.open_memmap(g_path, "w+", np.float32, (len(tiles), 4, 255, 255, 4))
        R = np.zeros((len(tiles), 255, 255, 4), np.float32)
        lrs = [np.asarray(listing.get_tile("nexus", e.id, entry=e).lr_e, np.float32) for e in tiles]
        for j, lr in enumerate(lrs):
            x = tf.constant(lr[None])
            sr, _a = fwd(x)
            R[j] = sr.numpy()[0].reshape(255, 2, 255, 2, 4).sum((1, 3))
            for b in range(4):
                G[j, b] = gain(x, tf.constant(b)).numpy()[0]
        G.flush()
        try:
            headers = [WCS(listing.required_lr_header(e)).celestial.to_header_string() for e in tiles]
            payload = gain_profile(G, R, lrs, headers)
        finally:
            del G
            os.remove(g_path)
        return {**payload, "tiles": [e.id for e in tiles]}, None

    return bt.stage(info, "outskirts_gain", compute)


def gain_profile(G: np.ndarray, R: np.ndarray, lrs: list[np.ndarray], headers: list[str]) -> dict:
    """Blob gain medians and A_fit / LR per (band, host magnitude bin, ring)."""
    cat = catalogue()
    factors = block_factors()
    k = np.pad(kernels().numpy()[..., 0], ((0, 1), (0, 1), (0, 0)))
    psf_lr = k.reshape(21, 2, 21, 2, 4).sum((1, 3))
    psf_lr /= psf_lr.sum((0, 1))
    blob = np.stack([ndimage.gaussian_filter(np.pad(psf_lr[..., c], 12), 3.0) for c in range(4)], -1)
    blob /= blob.sum((0, 1))
    nm, nr = len(MAG_EDGES) - 1, len(R_EDGES) - 1
    star_cls = [CLASSES.index("star core"), CLASSES.index("star wing")]
    K = fit_kernel(R, lrs, factors)
    gain_vals = [[[[] for _ in range(nr)] for _ in range(nm)] for _ in range(4)]
    fsum = np.zeros((4, nm, nr, 2))
    for j, lr in enumerate(lrs):
        r = np.asarray(R[j], np.float64)
        a_fit = np.stack([ndimage.correlate(r[..., b], K[b], mode="constant") for b in range(4)],
                         -1)[10:-10, 10:-10]
        f = tile_features(np.asarray(lr), a_fit, headers[j], cat)
        rn, mag, hole = f["rnorm"][:, 0], f["mag"][:, 0], f["hole"]
        mi = np.where(np.isfinite(mag), np.clip(np.digitize(np.nan_to_num(mag), MAG_EDGES) - 1, 0, nm - 1),
                      -1)
        ri = np.clip(np.digitize(rn, R_EDGES) - 1, 0, nr - 1)
        for b in range(4):
            nonstar = ~np.isin(f["cls"][:, b], star_cls) & (mi >= 0)
            m = nonstar & ~hole[:, b] & np.isfinite(f["diff"][:, b]) & np.isfinite(f["lr"][:, b])
            np.add.at(fsum[b, :, :, 0], (mi[m], ri[m]), f["diff"][m, b])
            np.add.at(fsum[b, :, :, 1], (mi[m], ri[m]), f["lr"][m, b])
            g = np.asarray(G[j, b, :, :, b], np.float64)
            ext = ndimage.correlate(g, blob[..., b], mode="constant")[GAIN_LO:GAIN_HI, GAIN_LO:GAIN_HI]
            ext = ext.ravel()
            gm, gr, gs = (_inner(v) for v in (mi, ri, nonstar))
            for a_ in range(nm):
                for r_ in range(nr):
                    s = gs & (gm == a_) & (gr == r_)
                    if s.any():
                        gain_vals[b][a_][r_].append(ext[s].astype(np.float32))
    gmed = np.full((4, nm, nr), np.nan)
    gn = np.zeros((4, nm, nr), int)
    gmed_faint = np.full((4, nr), np.nan)
    for b in range(4):
        for r_ in range(nr):
            pooled = []
            for a_ in range(nm):
                v = np.concatenate(gain_vals[b][a_][r_]) if gain_vals[b][a_][r_] else np.zeros(0)
                gn[b, a_, r_] = v.size
                if v.size >= 30:
                    gmed[b, a_, r_] = np.median(v)
                if a_ >= 2:
                    pooled.append(v)
            v = np.concatenate(pooled) if pooled else np.zeros(0)
            if v.size >= 30:
                gmed_faint[b, r_] = np.median(v)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = 1 + fsum[..., 0] / np.where(fsum[..., 1] > 0, fsum[..., 1], np.nan)
        ff = fsum[:, 2:].sum(1)
        ratio_faint = 1 + ff[..., 0] / np.where(ff[..., 1] > 0, ff[..., 1], np.nan)
    return {"r_edges": R_EDGES.tolist(), "mag_edges": MAG_EDGES.tolist(), "gain_median": gmed, "gain_n": gn,
            "ratio": ratio, "gain_median_m_gt_19.5": gmed_faint, "ratio_m_gt_19.5": ratio_faint,
            "K_centre": K[:, KERNEL_HALF, KERNEL_HALF]}
