"""``psfs``: the ePSF of each spatial cluster, one tier per band."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.io import fits_values
from euclid_polish.io.tolerant import finite, read_json
from euclid_polish.psf.core import PSF
from euclid_polish_lab.web import job_config
from euclid_polish_lab.web.helpers.psf_inventory import cached_psf_clusters_json, cached_psf_dir
from euclid_polish_lab.web.viewer.collection import Collection, Params, Served, ViewerError, item_at
from euclid_polish_lab.web.viewer.display import ASINH_KNEE_E, BAND_NAMES, as_hwc

_UINT32_MAX = int(np.iinfo(np.uint32).max)


def _band_files() -> dict[str, str]:
    """The synchronized ePSF file of each band that has one."""
    folder = cached_psf_dir()
    if not folder:
        return {}
    paths = {band.name: os.path.join(folder, band.psf_fits_filename) for band in Config.BANDS}
    return {name: path for name, path in paths.items() if os.path.isfile(path)}


def _cluster_images(hdul: fits.HDUList) -> list[tuple[np.ndarray, fits.Header]]:
    """The ePSF of each cluster. A file with several images starts with their mean, which is not a cluster."""
    images = fits_values.images(hdul)
    return images[1:] if len(images) > 1 else images


def _cluster_count(path: str) -> int:
    with fits.open(path, memmap=True) as hdul:
        header = fits_values.image_hdu(hdul).header
        if "NPSF" in header:
            return max(1, int(fits_values.number(header, "NPSF")))
        return max(1, len(_cluster_images(hdul)))


def _cluster_positions() -> list[dict[str, Any]]:
    """The centers of the clusters in the synchronized metadata, none when it is missing or damaged."""
    path = cached_psf_clusters_json()
    clusters = ((read_json(path) if path else None) or {}).get("clusters", [])
    return [cluster if isinstance(cluster, dict) else {} for cluster in clusters]


def _meta(_params: Params) -> dict[str, Any]:
    counts = {name: _cluster_count(path) for name, path in _band_files().items()}
    count = max(counts.values(), default=0)
    positions = _cluster_positions()
    objects = []
    for index in range(count):
        position = positions[index] if index < len(positions) else {}
        ra, dec = finite(position.get("ra")), finite(position.get("dec"))
        objects.append({
            "id": f"cluster-{index + 1:03d}",
            "label": f"PSF cluster {index + 1:03d}",
            "tiers": [name for name, clusters in counts.items() if index < clusters],
            **({"ra": ra, "dec": dec} if ra is not None and dec is not None else {}),
        })
    return {
        "count": count,
        "tiers": [{"key": name, "label": name, "disabled": name not in counts, "unit": "arb"}
                  for name in BAND_NAMES],
        "default_tier": next(iter(counts), BAND_NAMES[0]),
        "band_names": list(BAND_NAMES),
        "objects": objects,
        "source": "FASRC cache",
        "render_mode": "log",
        "empty_label": "No synchronized FASRC PSFs are available.",
    }


def _preview_warp_settings() -> tuple[float, float]:
    """``(alpha_max, sigma)`` of the PSF warp that a training started now would use."""
    settings = job_config.load()
    return float(settings.psf_warp_alpha_max), float(settings.psf_warp_sigma)


def _warped(psf: PSF, raw_seed: str) -> tuple[np.ndarray, str]:
    """``(a training warp of the PSF, its label)``. The seed sets the strength and the displacements, so every
    band of a preview gets the same warp, as in training."""
    try:
        seed = int(raw_seed)
    except ValueError as exc:
        raise ViewerError(400, "psf_warp_seed must be an integer") from exc
    if not 0 <= seed <= _UINT32_MAX:
        raise ViewerError(400, "psf_warp_seed must be a uint32")
    alpha_max, sigma = _preview_warp_settings()
    if alpha_max < 0.0 or sigma <= 0.0:
        raise ViewerError(400, "invalid persisted PSF warp settings")
    rng = np.random.default_rng(seed)
    alpha = float(rng.uniform(0.0, alpha_max))
    warp_seed = int(rng.integers(0, _UINT32_MAX, dtype=np.uint32))
    warped = psf.elastic_warp(alpha, sigma, seed=warp_seed)
    # The label travels in an HTTP header, which is Latin-1: no Greek letters.
    return warped.data, f" · warped alpha={alpha:.1f}, sigma={sigma:g} px"


def _cube(index: int, tier: str, params: Params) -> Served:
    if tier not in BAND_NAMES:
        raise ViewerError(400, f"bad PSF band: {tier}")
    path = _band_files().get(tier)
    if path is None:
        raise ViewerError(404, f"{tier} PSF not synchronized")
    with fits.open(path, memmap=True) as hdul:
        image, header = item_at(_cluster_images(hdul), index, "PSF cluster out of range")
        data = np.asarray(image, dtype=np.float32).copy()
    pixel_scale = fits_values.number(header, "PXSCALE" if "PXSCALE" in header else "PIXSCALE", 0.0)
    label = f"{tier} PSF · cluster {index + 1:03d}"
    if "NSTARS" in header:
        label += f" · {int(fits_values.number(header, 'NSTARS')):,} stars"
    if params.get("psf_warp") == "1":
        # A kernel with corrected wings keeps its negative pixels, as in training.
        psf = PSF(data=data, pixel_scale=pixel_scale, signed=bool(header.get("SIGNED", False)))
        data, warp_label = _warped(psf, params.get("psf_warp_seed", "0"))
        label += warp_label
    return as_hwc(data), {
        "label": label,
        "asinh": ASINH_KNEE_E,
        "pixscale": pixel_scale,
        "unit": "arb",
    }


COLLECTION = Collection("psfs", _meta, _cube, saved_params=frozenset({"psf_warp", "psf_warp_seed"}))
