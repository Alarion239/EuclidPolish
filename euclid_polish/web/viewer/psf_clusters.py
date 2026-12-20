"""``psfs``: the ePSF of each spatial cluster, one tier per band."""

from __future__ import annotations

import json
import os
from typing import Any, cast

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.psf.core import PSF
from euclid_polish.web import job_config
from euclid_polish.web.helpers.status import (
    _cached_fasrc_psf_dir,
    _cached_psf_clusters_json,
)
from euclid_polish.web.viewer.collection import Collection, ViewerError
from euclid_polish.web.viewer.display import BAND_NAMES, as_hwc, finite_float
from euclid_polish.web.viewer.headers import as_image_hdu


def _band_files() -> dict[str, str]:
    """Return the already-synchronised FASRC ePSF paths by band."""
    psf_dir = _cached_fasrc_psf_dir()
    if not psf_dir:
        return {}
    return {
        band.name: os.path.join(psf_dir, band.psf_fits_filename)
        for band in Config.BANDS
        if os.path.isfile(os.path.join(psf_dir, band.psf_fits_filename))
    }


def _cluster_count(path: str) -> int:
    """Read the cluster count from FITS headers without materialising pixels."""
    with fits.open(path, memmap=True) as hdul:
        primary = cast(fits.PrimaryHDU, hdul[0])
        header_count = primary.header.get("NPSF")
        if header_count is not None:
            return max(1, int(cast(str | int, header_count)))
        image_hdus = [h for h in hdul if getattr(h, "data", None) is not None]
        return max(1, len(image_hdus) - 1) if len(image_hdus) > 1 else 1


def _cluster_positions() -> list[dict[str, Any]]:
    """Cluster centroids from the synced metadata sidecar (``[]`` if absent)."""
    path = _cached_psf_clusters_json()
    if not path:
        return []
    try:
        with open(path) as handle:
            clusters = json.load(handle).get("clusters", [])
    except (OSError, ValueError, AttributeError):
        return []
    return [cluster if isinstance(cluster, dict) else {} for cluster in clusters]


def _meta(_params: dict[str, str]) -> dict[str, Any]:
    paths = _band_files()
    counts = {name: _cluster_count(path) for name, path in paths.items()}
    count = max(counts.values(), default=0)
    tiers = [
        {"key": name, "label": name, "disabled": name not in counts, "unit": "arb"}
        for name in BAND_NAMES
    ]
    positions = _cluster_positions()
    objects = []
    for index in range(count):
        position = positions[index] if index < len(positions) else {}
        ra, dec = finite_float(position.get("ra")), finite_float(position.get("dec"))
        objects.append({
            "id": f"cluster-{index + 1:03d}",
            "label": f"PSF cluster {index + 1:03d}",
            "tiers": [name for name, n in counts.items() if index < n],
            **({"ra": ra, "dec": dec} if ra is not None and dec is not None else {}),
        })
    return {
        "count": count,
        "tiers": tiers,
        "default_tier": next(iter(counts), BAND_NAMES[0]),
        "band_names": list(BAND_NAMES),
        "objects": objects,
        "source": "FASRC cache",
        "render_mode": "log",
        "empty_label": "No synchronised FASRC PSFs are available.",
    }


def _preview_warp_settings() -> tuple[float, float]:
    """Current persisted training warp ``(alpha_max, sigma)`` for the demo."""
    cfg = job_config.load()
    return float(cfg.psf_warp_alpha_max), float(cfg.psf_warp_sigma)


def _cube(index: int, tier: str, params: dict[str, str]):
    if tier not in BAND_NAMES:
        raise ViewerError(400, f"bad PSF band: {tier}")
    path = _band_files().get(tier)
    if path is None:
        raise ViewerError(404, f"{tier} PSF not synchronised")

    with fits.open(path, memmap=True) as hdul:
        image_hdus = [
            image_hdu for raw_hdu in hdul
            if (image_hdu := as_image_hdu(raw_hdu)) is not None
            and image_hdu.data is not None
        ]
        cluster_hdus = image_hdus[1:] if len(image_hdus) > 1 else image_hdus
        if index < 0 or index >= len(cluster_hdus):
            raise ViewerError(404, "PSF cluster out of range")
        hdu = cluster_hdus[index]
        data = np.asarray(hdu.data, dtype=np.float32).copy()
        header = hdu.header
        pixel_scale = float(cast(
            str | float,
            header.get("PXSCALE", header.get("PIXSCALE", 0.0)),
        ))
        n_stars = header.get("NSTARS")
        label = f"{tier} PSF · cluster {index + 1:03d}"
        if n_stars is not None:
            label += f" · {int(cast(str | int, n_stars)):,} stars"

    if params.get("psf_warp") == "1":
        try:
            preview_seed = int(params.get("psf_warp_seed", "0"))
        except ValueError as exc:
            raise ViewerError(400, "psf_warp_seed must be an integer") from exc
        if preview_seed < 0 or preview_seed > np.iinfo(np.uint32).max:
            raise ViewerError(400, "psf_warp_seed must be a uint32")

        # Derive both draws from the visible sample seed.  The same request
        # parameters therefore reproduce the same alpha + displacement field
        # in every band, exactly like one shared training PSFSample.
        alpha_max, sigma = _preview_warp_settings()
        if alpha_max < 0.0 or sigma <= 0.0:
            raise ViewerError(400, "invalid persisted PSF warp settings")
        rng = np.random.default_rng(preview_seed)
        alpha = float(rng.uniform(0.0, alpha_max))
        warp_seed = int(rng.integers(
            0, np.iinfo(np.uint32).max, dtype=np.uint32,
        ))
        data = PSF(
            data=data,
            pixel_scale=pixel_scale,
        ).elastic_warp(
            alpha,
            sigma,
            seed=warp_seed,
        ).data
        # This label travels in ``X-Cube-Label``.  Werkzeug's development
        # server serialises HTTP headers as Latin-1, so keep parameter names
        # ASCII even though the React control can safely render Greek symbols.
        label += f" · warped alpha={alpha:.1f}, sigma={sigma:g} px"
    return as_hwc(data), {
        "label": label,
        "asinh": float(Config.STRETCH_SCALE_E),
        "pixscale": pixel_scale,
        "unit": "arb",                    # normalised kernel, not on the sky
    }


COLLECTION = Collection("psfs", _meta, _cube)
