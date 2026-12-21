"""The ePSFs of FASRC, as they are copied on this machine, for Synthetic › PSF."""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from typing import Any

from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.instrument import Band
from euclid_polish.io.tolerant import read_json
from euclid_polish.psf import PSF
from euclid_polish.psf.psf_library import psf_inventory
from euclid_polish_lab.io.fasrc_cache import local_path_for, records_local_dir
from euclid_polish_lab.io.fs_stamp import stat_key
from euclid_polish_lab.web import fasrc_config
from euclid_polish_lab.web.helpers import sky_records
from euclid_polish_lab.web.helpers.paths import safe_relpath

#: Cluster-metadata sidecar living next to the ePSF FITS on FASRC — per
#: cluster centroid RA/Dec + star count, dumped from the VIS ePSF headers.
#: Kilobytes, so the Synthetic › PSF cluster map can show EVERY FASRC cluster without
#: pulling the multi-hundred-MB kernel stack down.
PSF_CLUSTERS_META = "euclid_psf_clusters.json"


def cached_psf_clusters_json() -> str | None:
    """Local cached copy of the FASRC cluster-metadata JSON, or ``None`` when
    it has not been synced yet. Read-only — no rsync on page load."""
    cfg = fasrc_config.load()
    local = local_path_for(f"{cfg.data_dir}/euclid_psf/{PSF_CLUSTERS_META}")
    return local if os.path.isfile(local) else None


def cached_psf_dir() -> str | None:
    """Local cache dir holding the FASRC ePSFs **without** triggering a fetch.

    Page renders read whatever was last synced (fast, no SSH round-trip); the
    explicit "Synchronise" button (``/api/euclid-psf/sync``) is the only thing
    that re-rsyncs. Returns None if nothing has been synced down yet."""
    cfg = fasrc_config.load()
    local_dir: str | None = None
    for band in Config.BANDS:
        local = local_path_for(
            f"{cfg.data_dir}/euclid_psf/{band.psf_fits_filename}")
        if os.path.isfile(local):
            local_dir = os.path.dirname(local)
    return local_dir


def psf_sync_status_path() -> str:
    """Where the last ePSF sync records each band's outcome (in the cache
    root: evicting it only loses the "no empirical PSF" distinction)."""
    return os.path.join(Config.FASRC_CACHE_DIR, "euclid_psf_sync.json")


def read_psf_sync_status() -> dict[str, Any] | None:
    return read_json(psf_sync_status_path())


def write_psf_sync_status(bands: dict[str, dict[str, Any]],
                          clusters_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge one sync's per-band outcomes into the status file."""
    previous = read_psf_sync_status() or {}
    merged = dict(previous.get("bands") or {})
    now = time.time()
    for band, outcome in bands.items():
        merged[band] = {**outcome, "checked_at": now}
    payload = {"checked_at": now, "bands": merged,
               "clusters_meta": clusters_meta if clusters_meta is not None
               else previous.get("clusters_meta")}
    path = psf_sync_status_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as handle:
        json.dump(payload, handle)
    os.replace(tmp, path)
    return payload


def remote_missing(error: str | None) -> bool:
    """A fetch error that means "the file does not exist on FASRC"."""
    text = (error or "").lower()
    return "no such file" in text or "not found on remote" in text


def _psf_band_path(band) -> str:
    cfg = fasrc_config.load()
    return local_path_for(f"{cfg.data_dir}/euclid_psf/{band.psf_fits_filename}")


_PSF_HEADER_MEMO: dict[str, tuple[tuple, dict[str, Any]]] = {}


def _primary_hdu(hdul: fits.HDUList) -> fits.PrimaryHDU:
    primary = hdul[0]
    if not isinstance(primary, fits.PrimaryHDU):
        raise ValueError("the file does not start with a primary HDU")
    return primary


def _header_float(header: fits.Header, *keys: str) -> float | None:
    """The first of the cards that holds a number."""
    for key in keys:
        card = header.get(key)
        if not isinstance(card, int | float | str):
            continue
        with contextlib.suppress(ValueError):
            value = float(card)
            if not math.isnan(value):
                return value
    return None


def _header_int(header: fits.Header, key: str) -> int | None:
    value = _header_float(header, key)
    return None if value is None else int(value)


def _measured_mean_fwhm(data, pixel_scale: float | None) -> float | None:
    """FWHM (arcsec) of HDU0's mean kernel measured from its pixels, the way
    :meth:`PSFSet.mean` measures it; ``None`` when it can't be measured."""
    if data is None or getattr(data, "ndim", 0) != 2 or not pixel_scale:
        return None
    return PSF(data=data, pixel_scale=float(pixel_scale)).measure_fwhm_arcsec()


def psf_file_summary(path: str) -> dict[str, Any]:
    """Header summary of one cached ePSF file (memoised per file state):
    ``{n_psf, shape, pixel_scale, fwhm_arcsec, clusters: [{index, ra, dec,
    n_stars, fwhm_arcsec}]}`` — HDU0 is the mean kernel, HDU1…K the spatial
    clusters. Only HDU0's pixels are ever read, and only when it has no
    ``FWHM`` card: the mean kernel's FWHM is then measured from them."""
    real = os.path.realpath(path)
    key = stat_key(real)
    hit = _PSF_HEADER_MEMO.get(real)
    if hit is not None and hit[0] == key:
        return hit[1]
    with fits.open(real, memmap=True, lazy_load_hdus=True) as hdul:
        mean_kernel = _primary_hdu(hdul)
        primary = mean_kernel.header
        shape = [_header_int(primary, "NAXIS2") or 0, _header_int(primary, "NAXIS1") or 0]
        clusters = []
        for index, hdu in enumerate(hdul[1:]):
            header = hdu.header
            if (_header_int(header, "NAXIS") or 0) < 2:
                continue
            clusters.append({
                "index": index + 1,
                "ra": _header_float(header, "RA"),
                "dec": _header_float(header, "DEC"),
                "n_stars": _header_int(header, "NSTARS"),
                "fwhm_arcsec": _header_float(header, "FWHM"),
            })
        n_psf = _header_int(primary, "NPSF")
        pixel_scale = _header_float(primary, "PXSCALE", "PIXSCALE")
        fwhm = _header_float(primary, "FWHM")
        if fwhm is None:
            fwhm = _measured_mean_fwhm(mean_kernel.data, pixel_scale)
        summary = {
            "n_psf": n_psf if n_psf is not None else max(1, len(clusters)),
            "shape": shape,
            "pixel_scale": pixel_scale,
            "fwhm_arcsec": fwhm,
            "clusters": clusters,
        }
    _PSF_HEADER_MEMO[real] = (key, summary)
    return summary


def _psf_band_row(band: Band, last: dict[str, Any] | None
                  ) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """One band of the inventory and the summary of its cached file (``last``
    is the outcome of its last sync)."""
    path = _psf_band_path(band)
    item: dict[str, Any] = {
        "name": band.name,
        "fwhm": band.psf_fwhm_arcsec,
        "oversampling": band.epsf_oversampling,
        "epsf_pixel_scale": band.epsf_pixel_scale_arcsec,
        "last_sync": last,
    }
    try:
        st = os.stat(path)
    except OSError:
        failed = last is not None and not last.get("ok")
        error = last.get("error") if last is not None and failed else None
        if failed and remote_missing(error):
            item.update(state="no_empirical", empirical=False)
        else:
            item.update(state="not_cached", empirical=False, error=error)
        return item, None
    item.update(state="empirical", empirical=True, path=safe_relpath(path) or path,
                size_bytes=int(st.st_size), synced_at=float(st.st_mtime))
    try:
        summary = psf_file_summary(path)
    except Exception as exc:  # noqa: BLE001 - a broken file is reported, not raised
        item["error"] = f"{type(exc).__name__}: {exc}"
        return item, None
    item.update(n_psf=summary["n_psf"], shape=summary["shape"],
                pixel_scale=summary["pixel_scale"], measured_fwhm=summary["fwhm_arcsec"])
    return item, summary


def _read_psf_clusters(path: str) -> list[dict[str, Any]]:
    """The rows of the cluster-metadata JSON; none from a damaged file."""
    return [row for row in (read_json(path) or {}).get("clusters", []) if isinstance(row, dict)]


def _psf_cluster_row(row: dict[str, Any], index: int,
                     summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """One spatial cluster: the FWHM of each band comes from its cached file,
    else from what the cluster's own row recorded."""
    fwhm_by_band: dict[str, float | None] = {}
    for name, summary in summaries.items():
        match = next((c for c in summary["clusters"] if c["index"] == index), None)
        fwhm_by_band[name] = match.get("fwhm_arcsec") if match else None
    recorded = row.get("fwhm_by_band")
    if isinstance(recorded, dict):
        for name, value in recorded.items():
            if fwhm_by_band.get(name) is None and isinstance(value, int | float):
                fwhm_by_band[name] = float(value)
    vis_fwhm = row.get("fwhm_arcsec")
    if fwhm_by_band.get(Config.BAND_VIS.name) is None and isinstance(vis_fwhm, int | float):
        fwhm_by_band[Config.BAND_VIS.name] = float(vis_fwhm)
    ra, dec, n_stars = row.get("ra"), row.get("dec"), row.get("n_stars")
    return {
        "index": index, "id": f"cluster-{index:03d}",
        "ra": ra if isinstance(ra, int | float) else None,
        "dec": dec if isinstance(dec, int | float) else None,
        "n_stars": int(n_stars) if isinstance(n_stars, int | float) else None,
        "fwhm_by_band": fwhm_by_band,
    }


def psf_inventory_payload() -> dict[str, Any]:
    """The ePSF inventory of Synthetic › PSF (local cache only — no SSH).

    Per band ``state``:

    * ``empirical`` — the FASRC ePSF is synchronised locally (``path``,
      ``synced_at``, header summary);
    * ``no_empirical`` — the last sync found no ePSF on FASRC for this band:
      generation uses the Gaussian fallback (``fwhm`` from the config);
    * ``not_cached`` — not synchronised yet (or the last sync failed for
      another reason, ``error``): FASRC may well have one.

    ``clusters``: one row per spatial cluster (from the synced metadata JSON,
    else the cached VIS headers) with RA/Dec, star count and the per-band
    FWHM wherever a cached band file carries it."""
    status = read_psf_sync_status() or {}
    sync_bands = status.get("bands") or {}
    bands = []
    summaries: dict[str, dict[str, Any]] = {}
    for band in Config.BANDS:
        item, summary = _psf_band_row(band, sync_bands.get(band.name) or None)
        bands.append(item)
        if summary is not None:
            summaries[band.name] = summary
    meta_path = cached_psf_clusters_json()
    recorded = _read_psf_clusters(meta_path) if meta_path else []
    measured = summaries.get(Config.BAND_VIS.name, {}).get("clusters", [])
    return {
        "bands": bands,
        "generation": _records_psf_generation(),
        "clusters": [_psf_cluster_row(row, int(row.get("index") or position + 1), summaries)
                     for position, row in enumerate(recorded or measured)],
        "clusters_source": "metadata" if recorded else ("vis_headers" if measured else None),
        "clusters_meta": {"present": bool(meta_path),
                          "synced_at": os.path.getmtime(meta_path) if meta_path else None},
        "last_sync": status.get("checked_at"),
    }


def _records_psf_generation() -> dict[str, Any] | None:
    """The PSFs the last generation run used, from the local records'
    provenance (the newest split that recorded them): ``{subset, psf_kinds:
    {band: empirical | gaussian}, run, created}``, or ``None`` when no local
    split recorded them (records generated before the stamp, or not synced)."""
    records_dir = records_local_dir()
    if not os.path.isdir(records_dir):
        return None
    found = [(subset, info) for subset in sky_records.SUBSETS
             if (info := sky_records.records_generation(records_dir, subset)) is not None]
    if not found:
        return None
    subset, info = max(found, key=lambda item: str(item[1].get("created") or ""))
    return {"subset": subset, **info}


def psf_status() -> dict[str, Any]:
    # Read the local cache only — no rsync on page load. The Synchronise
    # button pulls fresh ePSFs from FASRC on demand.
    psf_dir = cached_psf_dir()
    # No FASRC PSFs yet → every band shows the Gaussian fallback (rather
    # than reading whatever stale ePSF might sit in the local data dir).
    inv = (psf_inventory(psf_dir=psf_dir) if psf_dir
           else {b.name: None for b in Config.BANDS})
    bands = []
    for b in Config.BANDS:
        path = inv.get(b.name)
        item = {
            "name":           b.name,
            "fwhm":           b.psf_fwhm_arcsec,
            "oversampling":   b.epsf_oversampling,
            "epsf_pixel_scale": b.epsf_pixel_scale_arcsec,
            "empirical":      path is not None,
            "path":           path,
        }
        if path:
            try:
                psf = PSF.from_fits(path)
                item["shape"]      = list(psf.data.shape)
                item["pixel_scale"]= psf.pixel_scale
                # Number of position-dependent cluster PSFs in the file
                # (NPSF header on the multi-extension format; 1 for a legacy
                # single-PSF FITS).
                with fits.open(path) as _hdul:
                    n_psf = _header_int(_primary_hdu(_hdul).header, "NPSF")
                item["n_psf"] = 1 if n_psf is None else n_psf
            except Exception as e:
                item["error"] = str(e)
        bands.append(item)
    return {"bands": bands}
