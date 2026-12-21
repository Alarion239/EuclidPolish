"""The inputs of the outskirt injection: the committed ones, which :func:`regenerate_inputs` rebuilds,
the starless truths, and the hosts."""
from __future__ import annotations

import json
import os
from collections.abc import Iterator
from itertools import islice

import numpy as np
from astropy.convolution import convolve
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from photutils.segmentation import SourceCatalog, deblend_sources, detect_sources, make_2dgaussian_kernel

from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish.image.collection import ImageSet
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.io.npz import write_npz
from euclid_polish.training.target_blur import blur_target_array
from euclid_polish_lab.eval.battery.common import Battery
from euclid_polish_lab.eval.battery.outskirt_network import KERNEL_HALF, block_factors, fit_kernel, rebin
from euclid_polish_lab.eval.battery.outskirt_sources import catalog
from euclid_polish_lab.eval.battery.records import SyntheticRecords
from euclid_polish_lab.eval.jwst_tiles import nexus_entries
from euclid_polish_lab.eval.real_tiles import listing

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
N_HOSTS = 40
SYN_HOST_OFFSET = 50            # synthetic host of galaxy j: test field j + 50


def load_inputs() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """``(K (4, 21, 21), synthetic sources)`` — the committed inputs."""
    K = np.load(os.path.join(DATA, "K_syn.npy"))
    with np.load(os.path.join(DATA, "sources_syn.npz")) as data:
        src = {k: data[k] for k in data.files}
    return K, src


def _in_order(records_dir: str, name: str, n: int | None = None) -> Iterator[Image]:
    """The first ``n`` records of a file (None: all), which must be the test fields 0, 1, 2, …"""
    path = tfrecord_path(records_dir, name)
    found = 0
    for i, record in enumerate(ImageSet.read(path, num_images=n)):
        if record.index != i:
            raise ValueError(f"{path}: record {i} is test field {record.index}. The outskirt test takes the "
                             "fields by their number; sync or generate the test records again")
        found += 1
        yield record
    if n is not None and found < n:
        raise ValueError(f"{path} holds {found} of the {n} test fields that the outskirt test needs; "
                         "sync or generate the test records again")


def rc_rows(bt: Battery, n: int) -> np.ndarray:
    """The starless targets of test fields 0 … n−1 at the target PSF, 2 × 2
    summed to the LR grid ``(n, 255, 255, 4)`` float32 (``RC_syn``)."""
    def compute():
        fwhm = float(Config.TARGET_PSF_FWHM_ARCSEC)
        rows = []
        for clean in _in_order(bt.records.folder, "clean_test", n):
            t = blur_target_array(np.asarray(clean.data, np.float32), fwhm,
                                  pixel_scale_arcsec=clean.pixel_scale_arcsec)
            rows.append(rebin(np.asarray(t, np.float32)))
        return {"n": n}, {"rc": np.stack(rows).astype(np.float32)}

    bt.stage(None, f"outskirt_rc_{n}", compute)
    return bt.store.arrays(None, f"outskirt_rc_{n}")["rc"]


def synthetic_hosts(records_dir: str, n: int) -> np.ndarray:
    """The LR inputs of test fields 50 … 50 + n − 1 ``(n, 255, 255, 4)`` float32."""
    records = _in_order(records_dir, "dirty_test", SYN_HOST_OFFSET + n)
    return np.stack([np.asarray(lr.data, np.float32) for lr in islice(records, SYN_HOST_OFFSET, None)])


def real_host_ids(n: int) -> list[str]:
    """40 NEXUS tiles evenly spread over the field (the injection's real hosts)."""
    entries = nexus_entries()
    pick = np.linspace(0, len(entries) - 1, N_HOSTS).astype(int)[:n]
    return [entries[i].id for i in pick]


def real_lr(tile_id: str) -> np.ndarray:
    return np.asarray(listing.get_tile("nexus", tile_id).lr_e, np.float32)


def _detect(vis: np.ndarray):
    hole = (vis == 0) | ~np.isfinite(vis)
    img = np.where(hole, 0.0, vis)
    sm = convolve(img, make_2dgaussian_kernel(2.0, size=5), mask=hole, normalize_kernel=True)
    _, med, std = sigma_clipped_stats(sm[~hole], sigma=3.0)
    seg = detect_sources(sm - med, 2.5 * std, npixels=10, mask=hole)
    if seg is None:
        return None, None
    seg = deblend_sources(sm - med, seg, npixels=10, nlevels=32, contrast=0.005, progress_bar=False)
    return SourceCatalog(img - med, seg, convolved_data=sm - med, mask=hole), seg


def _rows(cat) -> dict[str, np.ndarray]:
    kr = np.asarray(cat.kron_radius.value, float) * np.asarray(cat.semimajor_sigma.value, float)
    flux = np.asarray(cat.kron_flux, float)
    flux = np.where(np.isfinite(flux) & (flux > 0), flux, np.asarray(cat.segment_flux, float))
    return {"x": np.asarray(cat.xcentroid, float), "y": np.asarray(cat.ycentroid, float),
            "kron_px": np.where(np.isfinite(kr) & (kr > 0), kr, 1.5),
            "ellipticity": np.nan_to_num(np.asarray(cat.ellipticity.value, float)),
            "theta": np.deg2rad(np.nan_to_num(np.asarray(cat.orientation.value, float))),
            "flux": flux, "label": np.asarray(cat.labels)}


def regenerate_inputs(out_dir: str, records_dir: str | None = None, log=print) -> dict[str, str]:
    """Rebuild ``K_syn.npy``, ``sources_syn.npz`` and ``outskirt_zp.json`` into
    ``out_dir`` from the test records, the NEXUS tiles and the MER catalog
    (no model runs)."""
    os.makedirs(out_dir, exist_ok=True)
    rdir = SyntheticRecords.at(records_dir).folder
    fwhm = float(Config.TARGET_PSF_FWHM_ARCSEC)
    factors = block_factors()
    streams = [_in_order(rdir, name) for name in ("dirty_test", "hr_test", "clean_test")]
    lr_syn, RT, RC = [], [], []
    for lr, hr, clean in zip(*streams, strict=False):
        lr_syn.append(np.asarray(lr.data, np.float32))
        for dst, im in ((RT, hr), (RC, clean)):
            t = blur_target_array(np.asarray(im.data, np.float32), fwhm,
                                  pixel_scale_arcsec=im.pixel_scale_arcsec)
            dst.append(rebin(np.asarray(t, np.float32)))
    K = fit_kernel(np.asarray(RT), lr_syn, factors)
    np.save(os.path.join(out_dir, "K_syn.npy"), K)
    log(f"K_syn center {K[:, KERNEL_HALF, KERNEL_HALF].round(3)}")
    # the VIS e⁻ → AB zero point from the real MER cross-match
    mer = catalog()
    zp_terms = []
    for n, entry in enumerate(nexus_entries()):
        lr = np.asarray(listing.get_tile("nexus", entry.id, entry=entry).lr_e, np.float32)
        cat, _seg = _detect(np.asarray(lr[..., 0], np.float64))
        if cat is None:
            continue
        r = _rows(cat)
        header = WCS(listing.required_lr_header(entry)).celestial.to_header_string()
        mx, my = WCS(fits.Header.fromstring(header)).world_to_pixel_values(mer["right_ascension"],
                                                                            mer["declination"])
        inside = np.flatnonzero((mx > -3) & (mx < 258) & (my > -3) & (my < 258))
        for s in range(len(r["x"])):
            d = np.hypot(mx[inside] - r["x"][s], my[inside] - r["y"][s])
            if d.size and d.min() < 2.0:
                j = inside[np.argmin(d)]
                if 18 < mer["mag"][j] < 21 and r["flux"][s] > 0:
                    zp_terms.append(mer["mag"][j] + 2.5 * np.log10(r["flux"][s]))
        if n % 100 == 0:
            log(f"zero point: tile {n}")
    zp = float(np.median(zp_terms))
    syn: dict[str, list] = {}
    for i, lr in enumerate(lr_syn):
        cat, seg = _detect(np.asarray(lr[..., 0], np.float64))
        if cat is None or seg is None:
            continue
        r = _rows(cat)
        tr, c = np.asarray(RT[i][..., 0], np.float64), np.asarray(RC[i][..., 0], np.float64)
        labels = seg.data
        tot = np.bincount(labels.ravel(), weights=tr.ravel(), minlength=labels.max() + 1)
        stars = np.bincount(labels.ravel(), weights=(tr - c).ravel(), minlength=labels.max() + 1)
        star = stars[r["label"]] > 0.5 * np.maximum(tot[r["label"]], 1e-9)
        for k, v in r.items():
            syn.setdefault(k, []).append(v)
        syn.setdefault("tile", []).append(np.full(len(r["x"]), i))
        syn.setdefault("star", []).append(star)
    out = {k: np.concatenate(v) for k, v in syn.items()}
    out["mag"] = zp - 2.5 * np.log10(np.clip(out["flux"], 1e-3, None))
    write_npz(os.path.join(out_dir, "sources_syn.npz"), out)
    with open(os.path.join(out_dir, "outskirt_zp.json"), "w", encoding="utf-8") as fh:
        json.dump({"zp": zp}, fh)
    return {name: os.path.join(out_dir, name)
            for name in ("K_syn.npy", "sources_syn.npz", "outskirt_zp.json")}
