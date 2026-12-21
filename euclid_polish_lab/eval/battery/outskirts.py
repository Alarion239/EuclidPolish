"""Test 7 — galaxy outskirts: how much faint extended light a model keeps.

* **Injection.** 40 noise-free synthetic galaxies (the starless truth of test
  fields 0–39, ``RC``, re-observed by a fitted LR kernel ``K``) are added to a
  host and the model's response ``rebin(SR(host + K ⊛ RC)) − rebin(SR(host))``
  is summed in rings of r / r_Kron around each galaxy (host magnitude > 19.5),
  over the truth in the same rings: 1 = all injected light recovered. Hosts:
  real NEXUS tiles and other synthetic test fields (40–79 → fields 50–89)
  (``hosts``), and Gaussian noise at the real Euclid σ and lag-1 correlation or
  at the training (v5) ones (``deck``). The table quotes 2–2.5 r_Kron.
* **Real-sky gain profile.** On every tenth NEXUS tile: the backprop gain
  ∂ Σ A(SR) / ∂ LR (A = the SR re-observed through the mean ePSF) seen by a
  faint, slightly extended blob, and A_fit / LR with A_fit = K_fit ⊛ rebin(SR)
  (K_fit fitted per model), both per r / r_Kron ring of MER galaxies.

The network runs through :class:`~euclid_polish_lab.eval.knee_attribution.KneeNet`
inside one ``tf.function``. ``K`` and the detected sources of the synthetic
fields are committed (``data/K_syn.npy``, ``data/sources_syn.npz``);
:func:`.outskirt_inputs.regenerate_inputs` rebuilds them. ``RC`` comes from the
``clean_test`` records. The gain profile is in :mod:`.outskirt_gain`.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import NamedTuple

import numpy as np
import tensorflow as tf
from scipy import ndimage

from euclid_polish_lab.eval.battery.common import Battery, ModelInfo
from euclid_polish_lab.eval.battery.outskirt_inputs import (
    N_HOSTS,
    load_inputs,
    rc_rows,
    real_host_ids,
    real_lr,
    synthetic_hosts,
)
from euclid_polish_lab.eval.battery.outskirt_network import TRIM, network, rebin
from euclid_polish_lab.eval.battery.outskirt_sources import MAG_EDGES, R_EDGES, bins, field_maps, ring_names

#: Gaussian hosts: per-band σ (e⁻) and lag-1 correlation of real Euclid / training (v5) noise.
SIG = {"real": np.array([18.44, 1.972, 2.124, 2.095]), "syn": np.array([20.89, 2.101, 2.25, 2.165])}
LAG1 = {"real": np.array([0.196, 0.76, 0.762, 0.762]), "syn": np.array([0.243, 0.829, 0.832, 0.826])}
DECK_HOSTS = ("real-like noise", "training-like noise")
INJECT_HOSTS = ("real NEXUS tiles", "synthetic test fields")
N_RINGS = len(R_EDGES) - 1
RING_LIMIT = 9                  # r / r_Kron beyond which a pixel belongs to no galaxy
FAINT_BIN = 2                   # the first magnitude bin of the hosts with m > 19.5
N_BOOT = 4000
BOOT_SEED = 12345
#: The quoted ring (index into the r / r_Kron rings): 2–2.5 r_Kron.
QUOTED_RING = 4


# --------------------------------------------------------------------------- #
# injection
# --------------------------------------------------------------------------- #

class _Galaxy(NamedTuple):
    """One injected galaxy."""

    injected: np.ndarray            # its light through the LR kernel, (255, 255, 4)
    truth: np.ndarray               # its light on the valid grid
    inside: np.ndarray              # valid-grid pixels that belong to a galaxy
    mag_bin: np.ndarray
    ring: np.ndarray


def _galaxies(bt: Battery, n: int) -> Iterator[_Galaxy]:
    """The galaxies of the test fields 0 … n−1."""
    kernel, sources = load_inputs()
    for j, starless in enumerate(rc_rows(bt, n)):
        light = np.asarray(starless, np.float64)
        injected = np.stack([ndimage.correlate(light[..., b], kernel[b], mode="constant") for b in range(4)],
                            -1)
        r_norm, _dist, star, mag = field_maps(sources, j)
        mag_bin, ring = bins(r_norm, np.nan_to_num(mag, nan=99))
        yield _Galaxy(injected, light[TRIM:-TRIM, TRIM:-TRIM], ~star & (r_norm < RING_LIMIT), mag_bin, ring)


def _response(forward: Callable, host: np.ndarray, with_galaxy: np.ndarray) -> np.ndarray:
    """How much the SR changes, summed to the LR grid, on the valid grid."""
    def sr(lr: np.ndarray) -> np.ndarray:
        return rebin(forward(tf.constant(lr[None].astype(np.float32)))[0].numpy()[0])

    return (sr(with_galaxy) - sr(host))[TRIM:-TRIM, TRIM:-TRIM]


def _accumulate(total: np.ndarray, cells: tuple[np.ndarray, ...], where: np.ndarray,
                values: np.ndarray) -> None:
    """Add ``values (H, W, band)`` at the pixels ``where (H, W, band)`` to ``total (*cell, band)``, in the
    cell whose indices the arrays ``cells`` hold."""
    for b in range(4):
        ok = where[..., b]
        np.add.at(total[..., b], tuple(cell[ok] for cell in cells), values[..., b][ok])


def _gaussian_host(white: np.ndarray, key: str) -> np.ndarray:
    """White noise ``(255, 255, 4)`` smoothed to the correlation, and scaled to the σ, of a kind of noise."""
    host = np.empty(white.shape)
    for b in range(4):
        noise = ndimage.gaussian_filter(white[..., b], np.sqrt(1 / (4 * -np.log(LAG1[key][b]))), mode="wrap")
        host[..., b] = noise / noise.std() * SIG[key][b]
    return host


def run_deck(bt: Battery, info: ModelInfo) -> dict:
    """Gaussian hosts: ``acc (2 hosts, 2 [recovered, truth], ring, band)`` and
    the per-field sums ``acc_f (N, 2, 2, ring, band)``, host m > 19.5."""
    def compute():
        n = bt.limits.hosts or N_HOSTS
        forward, _gain = network(bt, info)
        # The total is not the sum of the fields: the order of the additions is in the stored digits.
        acc = np.zeros((2, 2, N_RINGS, 4))
        acc_f = np.zeros((n, 2, 2, N_RINGS, 4))
        for j, galaxy in enumerate(_galaxies(bt, n)):
            where = np.repeat((galaxy.inside & (galaxy.mag_bin >= FAINT_BIN))[..., None], 4, axis=-1)
            white = np.random.default_rng(j).standard_normal((255, 255, 4))
            for h, key in enumerate(("real", "syn")):
                host = _gaussian_host(white, key)
                recovered = _response(forward, host, host + galaxy.injected)
                for total in (acc[h], acc_f[j, h]):
                    _accumulate(total[0], (galaxy.ring,), where, recovered)
                    _accumulate(total[1], (galaxy.ring,), where, galaxy.truth)
        return {"hosts": list(DECK_HOSTS), "n_galaxies": n}, {"acc": acc, "acc_f": acc_f, "r_edges": R_EDGES}

    return bt.stage(info, "outskirts_deck", compute)


def run_hosts(bt: Battery, info: ModelInfo) -> dict:
    """Real NEXUS tiles and synthetic test fields as hosts: ``<host>_rec`` /
    ``<host>_tru`` ``(mag bin, ring, band)`` and ``acc_f (N, 2, 2, ring, band)``
    (host m > 19.5)."""
    def compute():
        n = bt.limits.hosts or N_HOSTS
        syn_hosts = synthetic_hosts(bt.records.folder, n)
        real_ids = real_host_ids(n)
        forward, _gain = network(bt, info)
        acc = {h: {k: np.zeros((len(MAG_EDGES) - 1, N_RINGS, 4)) for k in ("rec", "tru")}
               for h in ("real", "syn")}
        acc_f = np.zeros((n, 2, 2, N_RINGS, 4))
        for j, galaxy in enumerate(_galaxies(bt, n)):
            for h, (key, lr) in enumerate((("real", real_lr(real_ids[j])), ("syn", syn_hosts[j]))):
                host = np.asarray(lr, np.float64)
                measured = host != 0                                # a blank pixel stays blank
                recovered = _response(forward, host, np.where(measured, host + galaxy.injected, 0.0))
                where = galaxy.inside[..., None] & measured[TRIM:-TRIM, TRIM:-TRIM]
                faint = where & (galaxy.mag_bin >= FAINT_BIN)[..., None]
                for k, (name, values) in enumerate((("rec", recovered), ("tru", galaxy.truth))):
                    _accumulate(acc[key][name], (galaxy.mag_bin, galaxy.ring), where, values)
                    _accumulate(acc_f[j, h, k], (galaxy.ring,), faint, values)
        arrays = {"acc_f": acc_f, "r_edges": R_EDGES,
                  **{f"{h}_{k}": v for h, d in acc.items() for k, v in d.items()}}
        return {"hosts": list(INJECT_HOSTS), "n_galaxies": n, "real_tiles": real_ids}, arrays

    return bt.stage(info, "outskirts_hosts", compute)


# --------------------------------------------------------------------------- #
# summaries
# --------------------------------------------------------------------------- #

def deck_recovery(acc: np.ndarray) -> np.ndarray:
    """``(host, ring, band)`` recovered fraction of a deck ``acc``."""
    return acc[:, 0] / acc[:, 1]


def hosts_recovery(arrays: dict, host: str) -> np.ndarray:
    """``(ring, band)`` recovered fraction of an injection host, host m > 19.5."""
    return arrays[f"{host}_rec"][FAINT_BIN:].sum(0) / arrays[f"{host}_tru"][FAINT_BIN:].sum(0)


def boot_index(n: int) -> np.ndarray:
    """The field bootstrap's resamples (the same for every model: paired)."""
    return np.random.default_rng(BOOT_SEED).integers(0, n, size=(N_BOOT, n))


def boot_recovery(acc_f: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """``(B, host, ring)`` 4-band mean recovery of resampled per-field sums."""
    s = acc_f[idx].sum(1)
    return (s[:, :, 0] / s[:, :, 1]).mean(-1)


def _test_summary(bt: Battery, infos: list[ModelInfo], stage: str, hosts: tuple[str, ...],
                  recovery) -> dict:
    names = ring_names()
    data = {info.spec: bt.store.arrays(info, stage) for info in infos if bt.store.read(info, stage)}
    out: dict = {"rings": names, "hosts": list(hosts), "models": {}, "vs_baseline": {}}
    boots = {}
    for spec, d in data.items():
        rec = recovery(d)                                             # (host, ring, band)
        idx = boot_index(d["acc_f"].shape[0])
        boots[spec] = boot_recovery(d["acc_f"], idx)
        out["models"][spec] = {
            host: {"mean4": rec[h].mean(-1).tolist(), "per_band": rec[h].T.tolist(),
                   "boot68": {names[i]: np.percentile(boots[spec][:, h, i], [16, 50, 84]).tolist()
                              for i in range(len(names))}}
            for h, host in enumerate(hosts)}
    if infos and infos[0].spec in boots:
        base = boots[infos[0].spec]
        for info in infos[1:]:
            if info.spec not in boots or boots[info.spec].shape != base.shape:
                continue
            d = boots[info.spec] - base
            out["vs_baseline"][info.spec] = {
                host: {names[i]: np.percentile(d[:, h, i], [2.5, 50, 97.5]).tolist()
                       for i in range(len(names))}
                for h, host in enumerate(hosts)}
    return out


def summary(bt: Battery, infos: list[ModelInfo]) -> dict:
    deck = _test_summary(bt, infos, "outskirts_deck", DECK_HOSTS, lambda d: deck_recovery(d["acc"]))
    hosts = _test_summary(bt, infos, "outskirts_hosts", INJECT_HOSTS,
                          lambda d: np.stack([hosts_recovery(d, "real"), hosts_recovery(d, "syn")]))
    gain = {}
    for info in infos:
        res = bt.store.read(info, "outskirts_gain")
        if res is not None:
            g = np.array(res["gain_median_m_gt_19.5"], np.float64)
            q = np.array(res["ratio_m_gt_19.5"], np.float64)
            gain[info.spec] = {"gain_mean4": np.nanmean(g, 0).tolist(),
                               "ratio_mean4": np.nanmean(q, 0).tolist(),
                               "K_centre": res["K_centre"]}
    return {"deck": deck, "hosts": hosts, "gain": gain, "quoted_ring": ring_names()[QUOTED_RING]}
