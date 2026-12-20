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

Exactly the 2026-10-28/29 pipeline (underflux investigation, tests257
outskirts): the network runs through :class:`KneeNet` (the served member
read the way the console serves it) inside one ``tf.function``. Inputs: ``K``
and the synthetic sources (``data/K_syn.npy``, ``data/sources_syn.npz``, small,
committed; :func:`regenerate_inputs` rebuilds them) and ``RC``, rebuilt from the
``clean_test`` records.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from scipy import ndimage

from euclid_polish.eval.battery.common import Battery, ModelInfo
from euclid_polish.eval.battery.outskirt_inputs import (
    N_HOSTS,
    load_inputs,
    rc_rows,
    real_host_ids,
    real_lr,
    synthetic_hosts,
)
from euclid_polish.eval.battery.outskirt_network import TRIM, network, rebin
from euclid_polish.eval.battery.outskirt_sources import MAG_EDGES, R_EDGES, bins, maps, ring_names

#: Gaussian hosts: per-band σ (e⁻) and lag-1 correlation of real Euclid / training (v5) noise.
SIG = {"real": np.array([18.44, 1.972, 2.124, 2.095]), "syn": np.array([20.89, 2.101, 2.25, 2.165])}
LAG1 = {"real": np.array([0.196, 0.76, 0.762, 0.762]), "syn": np.array([0.243, 0.829, 0.832, 0.826])}
DECK_HOSTS = ("real-like noise", "training-like noise")
INJECT_HOSTS = ("real NEXUS tiles", "synthetic test fields")
N_BOOT = 4000
BOOT_SEED = 12345
#: The quoted ring (index into the r / r_Kron rings): 2–2.5 r_Kron.
QUOTED_RING = 4


def injected(rc: np.ndarray, K: np.ndarray) -> np.ndarray:
    return np.stack([ndimage.correlate(rc[..., b], K[b], mode="constant") for b in range(4)], -1)


# --------------------------------------------------------------------------- #
# injection
# --------------------------------------------------------------------------- #

def run_deck(bt: Battery, info: ModelInfo) -> dict:
    """Gaussian hosts: ``acc (2 hosts, 2 [recovered, truth], ring, band)`` and
    the per-field sums ``acc_f (N, 2, 2, ring, band)``, host m > 19.5."""
    def compute():
        n = bt.limits.hosts or N_HOSTS
        K, src = load_inputs()
        RC = rc_rows(bt, n)
        fwd, _ = network(bt, info)

        def sr(x):
            return rebin(fwd(tf.constant(x[None].astype(np.float32)))[0].numpy()[0])

        nr = len(R_EDGES) - 1
        acc = np.zeros((2, 2, nr, 4))
        acc_f = np.zeros((n, 2, 2, nr, 4))
        for j in range(n):
            rc = np.asarray(RC[j], np.float64)
            inj = injected(rc, K)
            rn, star, mag = maps(src, j)
            mi, ri = bins(rn, np.nan_to_num(mag, nan=99))
            sel = ~star & (rn < 9) & (mi >= 2)
            tru = rc[TRIM:-TRIM, TRIM:-TRIM]
            white = np.random.default_rng(j).standard_normal((255, 255, 4))
            for h, key in enumerate(("real", "syn")):
                base = np.empty((255, 255, 4))
                for b in range(4):
                    noise = ndimage.gaussian_filter(white[..., b], np.sqrt(1 / (4 * -np.log(LAG1[key][b]))),
                                                    mode="wrap")
                    base[..., b] = noise / noise.std() * SIG[key][b]
                rec = (sr(base + inj) - sr(base))[TRIM:-TRIM, TRIM:-TRIM]
                for b in range(4):
                    np.add.at(acc[h, 0, :, b], ri[sel], rec[..., b][sel])
                    np.add.at(acc[h, 1, :, b], ri[sel], tru[..., b][sel])
                    np.add.at(acc_f[j, h, 0, :, b], ri[sel], rec[..., b][sel])
                    np.add.at(acc_f[j, h, 1, :, b], ri[sel], tru[..., b][sel])
        return {"hosts": list(DECK_HOSTS), "n_galaxies": n}, {"acc": acc, "acc_f": acc_f, "r_edges": R_EDGES}

    return bt.stage(info, "outskirts_deck", compute)


def run_hosts(bt: Battery, info: ModelInfo) -> dict:
    """Real NEXUS tiles and synthetic test fields as hosts: ``<host>_rec`` /
    ``<host>_tru`` ``(mag bin, ring, band)`` and ``acc_f (N, 2, 2, ring, band)``
    (host m > 19.5)."""
    def compute():
        n = bt.limits.hosts or N_HOSTS
        K, src = load_inputs()
        RC = rc_rows(bt, n)
        syn_hosts = synthetic_hosts(bt.records.folder, n)
        real_ids = real_host_ids(n)
        fwd, _ = network(bt, info)

        def sr(x):
            return rebin(fwd(tf.constant(x[None].astype(np.float32)))[0].numpy()[0])

        nm, nr = len(MAG_EDGES) - 1, len(R_EDGES) - 1
        acc = {h: {k: np.zeros((nm, nr, 4)) for k in ("rec", "tru")} for h in ("real", "syn")}
        acc_f = np.zeros((n, 2, 2, nr, 4))
        for j in range(n):
            rc = np.asarray(RC[j], np.float64)
            inj = injected(rc, K)
            rn, star, mag = maps(src, j)
            mi, ri = bins(rn, np.nan_to_num(mag, nan=99))
            gal = ~star & (rn < 9)
            tru = rc[TRIM:-TRIM, TRIM:-TRIM]
            for h, (host, base) in enumerate((("real", np.asarray(real_lr(real_ids[j]), np.float64)),
                                              ("syn", np.asarray(syn_hosts[j], np.float64)))):
                ok_host = base != 0
                rec = (sr(np.where(ok_host, base + inj, 0.0)) - sr(base))[TRIM:-TRIM, TRIM:-TRIM]
                hole = ~ok_host[TRIM:-TRIM, TRIM:-TRIM]
                for b in range(4):
                    ok = gal & ~hole[..., b]
                    idx = (mi[ok], ri[ok])
                    np.add.at(acc[host]["rec"][..., b], idx, rec[..., b][ok])
                    np.add.at(acc[host]["tru"][..., b], idx, tru[..., b][ok])
                    f = ok & (mi >= 2)
                    np.add.at(acc_f[j, h, 0, :, b], ri[f], rec[..., b][f])
                    np.add.at(acc_f[j, h, 1, :, b], ri[f], tru[..., b][f])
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
    return arrays[f"{host}_rec"][2:].sum(0) / arrays[f"{host}_tru"][2:].sum(0)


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
