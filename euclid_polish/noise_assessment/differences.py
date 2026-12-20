"""Measure same-band exposure differences, and predict the noise of a median stack."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import sparse
from scipy.ndimage import map_coordinates

from . import BANDS
from .archive import digest, read_json, save_json, utc_now
from .numerics import (
    PropagatedNoise,
    bilinear_operator,
    convolution_operator,
    difference_measurement,
    median_prediction,
)

#: SHA-256 of the two source files that made the saved measurements. The fingerprint of every exposure pair
#: contains it, so a pair that is already measured is not measured again. Give it a new value when, and only
#: when, a change alters a measured number.
MEASUREMENT_CODE = {
    "exposures.py": "323ddcd28895ed47cafaf7bca1ede8aa86cd1d761ac0698ab21b3a99b526b102",
    "numerics.py": "f0acd48ee274c363fa5bef3ddc23d2c58c6fafa84e5d0da7383348846b0d1890",
}


def target_wcs(ra, dec, size, pixel_scale):
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [(size + 1) / 2, (size + 1) / 2]
    wcs.wcs.crval = [ra, dec]
    wcs.wcs.cdelt = [-pixel_scale / 3600, pixel_scale / 3600]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


def load_transformed(root, exposure, output_wcs, shape):
    path = Path(root) / exposure["arrays"]
    if digest(path) != exposure["arrays_sha256"]:
        raise ValueError("Exposure array checksum mismatch")
    with np.load(path) as arrays:
        science, rms, flags, bg = (arrays[k] for k in ("science", "rms", "flags", "background"))
        native_wcs = WCS(fits.Header.fromstring(str(arrays["wcs_header"]), sep="\n")).celestial
        yy, xx = np.indices(shape)
        x, y = native_wcs.world_to_pixel(output_wcs.pixel_to_world(xx, yy))
        valid = np.isfinite(science + bg + rms) & (rms > 0) & ((flags & 1) == 0)
        # Local Jacobian of the ACTUAL WCS transformation, including distortion.
        dxdy, dxdx = np.gradient(x)
        dydy, dydx = np.gradient(y)
        area = np.abs(dxdx * dydy - dxdy * dydx)
        matrix, covered = bilinear_operator(science.shape, x, y, valid)
        matrix = sparse.diags(area.ravel() * exposure["conversion"]["science_factor"]) @ matrix
        values = np.asarray(matrix @ np.where(valid, science - bg, 0).ravel()).reshape(shape)
        noise = PropagatedNoise(matrix.tocsr(), np.where(valid, rms * rms, 0), shape)
        psf = arrays["psf"].copy()
        sampling = exposure["psf"]["oversampling"]
        # Resample the supplied effective PSF with the local Jacobian. PSFEx
        # models already include detector response; do not integrate it twice.
        cy, cx = np.array(shape) // 2
        jacobian = np.array([[dxdx[cy, cx], dxdy[cy, cx]], [dydx[cy, cx], dydy[cy, cx]]])
        radius = (
            int(np.ceil(max(psf.shape) / sampling / np.linalg.svd(jacobian, compute_uv=False).min() / 2)) + 1
        )
        if radius >= min(cx, cy):
            raise ValueError("Output patch is too small for the supplied PSF support")
        ny, nx = np.indices(science.shape, dtype=float)
        px = (nx - x[cy, cx]) * sampling + (psf.shape[1] - 1) / 2
        py = (ny - y[cy, cx]) * sampling + (psf.shape[0] - 1) / 2
        native_psf = map_coordinates(psf, [py, px], order=1, mode="constant", cval=0, prefilter=False)
        geometric, _ = bilinear_operator(science.shape, x, y)
        response = (geometric @ native_psf.ravel()).reshape(shape) * area
        kernel = response[cy - radius : cy + radius + 1, cx - radius : cx + radius + 1].copy()
        if kernel.sum() <= 0:
            raise ValueError("PSF transformation has no positive normalization")
        kernel /= kernel.sum()
        return (
            values,
            noise,
            covered,
            kernel,
            {
                "pixel_area_factor_range": [float(area.min()), float(area.max())],
                "psf_resampling": "Supplied effective PSF sampled on native pixels, then propagated "
                "with actual bilinear weights and interpolation phase at patch "
                "center",
                "native_covariance": "Not supplied; diagonal native RMS model. Induced covariance "
                "retained exactly.",
            },
        )


def measure_exposures(root, draws=512, size=80):
    if not 48 <= size <= 96 or draws < 32:
        raise ValueError("Use 48–96 output pixels to bound covariance memory, and at least 32 MC draws")
    root = Path(root)
    manifest, exposures, summary = (
        read_json(root / name) for name in ("manifest.json", "exposures.json", "summary.json")
    )
    measurements, predictions = [], []
    previous = {
        r.get("measurement_fingerprint"): r
        for r in summary.get("exposure_measurements", [])
        if r.get("status") == "measured"
    }
    selected_ids = {r["patch_id"] for r in manifest.get("validation_selection", [])}
    for patch_id, pointing in exposures["pointings"].items():
        if selected_ids and patch_id not in selected_ids:
            continue
        patch = next(p for p in manifest["patches"] if p["patch_id"] == patch_id)
        for band in BANDS:
            available = [e for e in pointing["bands"].get(band, {}).values() if e.get("status") == "acquired"]
            available.sort(key=lambda e: (-e["conversion"]["exptime_s"], e["input_exposure_ids"][0]))
            base = {
                "patch_id": patch_id,
                "sample_id": patch["sample_id"],
                "field": patch["field"],
                "band": band,
                "stratum": pointing["selection"]["stratum"],
                "native_exposure_count": len(available),
            }
            if len(available) < 2:
                measurements.append(
                    {
                        **base,
                        "status": "unavailable",
                        "reason": "Fewer than two fully acquired independent exposures",
                    }
                )
                continue
            scale = 0.1 if band == "VIS" else 0.3
            wcs = target_wcs(patch["ra"], patch["dec"], size, scale)
            # Disjoint adjacent pairs after sorting by time: no pair reuses a frame.
            for pair_index in range(len(available) // 2):
                ea, eb = available[2 * pair_index : 2 * pair_index + 2]
                record = {
                    **base,
                    "pair_index": pair_index,
                    "input_exposure_ids": ea["input_exposure_ids"] + eb["input_exposure_ids"],
                    "exptime_s": [ea["conversion"]["exptime_s"], eb["conversion"]["exptime_s"]],
                    "pixel_scale_arcsec": scale,
                    "pairing": "Disjoint pairs, descending exposure time then product URL",
                }
                fingerprint = hashlib.sha256(
                    json.dumps(
                        {
                            "inputs": [ea["arrays_sha256"], eb["arrays_sha256"]],
                            "size": size,
                            "conversions": [ea["conversion"], eb["conversion"]],
                            "code": MEASUREMENT_CODE,
                        },
                        sort_keys=True,
                    ).encode()
                ).hexdigest()
                record["measurement_fingerprint"] = fingerprint
                if fingerprint in previous:
                    cached = previous[fingerprint]
                    files = [(cached["arrays"], cached["arrays_sha256"])] + list(
                        cached.get("operators", {}).items()
                    )
                    if all(
                        (root / path).exists() and digest(root / path) == checksum for path, checksum in files
                    ):
                        measurements.append(cached)
                        continue
                try:
                    a, na, va, pa, ma = load_transformed(root, ea, wcs, (size, size))
                    b, nb, vb, pb, mb = load_transformed(root, eb, wcs, (size, size))
                    ca, valid_a = convolution_operator((size, size), pb, va)
                    cb, valid_b = convolution_operator((size, size), pa, vb)
                    na = PropagatedNoise((ca @ na.operator).tocsr(), na.native_variance, (size, size))
                    nb = PropagatedNoise((cb @ nb.operator).tocsr(), nb.native_variance, (size, size))
                    aa, bb = (ca @ a.ravel()).reshape(size, size), (cb @ b.ravel()).reshape(size, size)
                    stats, arrays = difference_measurement(
                        aa,
                        bb,
                        na,
                        nb,
                        valid_a & valid_b,
                        ea["input_exposure_ids"],
                        eb["input_exposure_ids"],
                        block=16,
                    )
                    arrays.update(
                        {
                            "aligned_a": a,
                            "aligned_b": b,
                            "matched_a": aa,
                            "matched_b": bb,
                            "psf_a": pa,
                            "psf_b": pb,
                            "native_variance_a": na.native_variance,
                            "native_variance_b": nb.native_variance,
                        }
                    )
                    stem = f"{patch_id}_{band}_pair{pair_index}"
                    path = root / "arrays" / (stem + ".npz")
                    np.savez_compressed(path, **arrays)
                    sparse.save_npz(root / "arrays" / (stem + "_operator_a.npz"), na.operator)
                    sparse.save_npz(root / "arrays" / (stem + "_operator_b.npz"), nb.operator)
                    record.update(
                        {
                            "status": "measured" if stats["n_valid"] >= 64 else "unavailable",
                            "statistics": stats,
                            "arrays": str(path.relative_to(root)),
                            "arrays_sha256": digest(path),
                            "operators": {
                                str(p.relative_to(root)): digest(p)
                                for p in (
                                    root / "arrays" / (stem + "_operator_a.npz"),
                                    root / "arrays" / (stem + "_operator_b.npz"),
                                )
                            },
                            "transformations": [ma, mb],
                            "psf_limits": [
                                ea["psf"]["spatial_model_limit"],
                                eb["psf"]["spatial_model_limit"],
                            ],
                            "source_masking": (
                                "none; only documented invalid pixels and transformation borders excluded"
                            ),
                        }
                    )
                    if stats["n_valid"] < 64:
                        record["reason"] = stats["reason"]
                    if band == "VIS":
                        record["certification"] = "provisional: VIS PSF grid coordinates not verified"
                except (ValueError, KeyError, OSError) as exc:
                    record.update({"status": "unavailable", "reason": str(exc)})
                measurements.append(record)
                print(f"Difference {patch_id} {band} pair {pair_index}: {record['status']}", flush=True)
                summary["exposure_measurements"] = measurements
                save_json(root / "summary.json", summary)
            # An exact MER replica requires LayersStorage: association with a
            # tile alone does not establish which exposures survived MER cuts.
            mer_wcs = target_wcs(patch["ra"], patch["dec"], size, 0.1)
            try:
                transformed = [load_transformed(root, e, mer_wcs, (size, size)) for e in available]
                metadata, variance = median_prediction(
                    [t[1] for t in transformed],
                    [t[0] for t in transformed],
                    [t[2] for t in transformed],
                    draws=draws,
                )
                path = root / "arrays" / f"{patch_id}_{band}_median_prediction.npz"
                np.savez_compressed(
                    path,
                    predicted_variance=variance,
                    coverage_count=np.sum([t[2] for t in transformed], axis=0),
                )
                predictions.append(
                    {
                        **base,
                        **metadata,
                        "status": "conditional prediction",
                        "arrays": str(path.relative_to(root)),
                        "arrays_sha256": digest(path),
                        "input_exposure_ids": [e["input_exposure_ids"][0] for e in available],
                        "exptime_s": [e["conversion"]["exptime_s"] for e in available],
                        "limit": "Exact MER contributing layers/rejection metadata unavailable; "
                        "median of retrieved candidates, not a verified MER reproduction",
                        "signal_model": "Observed background-subtracted exposures held fixed in Monte "
                        "Carlo; noisy signal template limitation",
                    }
                )
            except ValueError as exc:
                predictions.append({**base, "status": "unavailable", "reason": str(exc)})
            summary["mer_predictions"] = predictions
            save_json(root / "summary.json", summary)
    summary["exposure_measured_at"] = utc_now()
    summary["exposure_processing_parameters"] = {
        "output_size": size,
        "draws": draws,
        "code_sha256": MEASUREMENT_CODE,
        "block_size_pixels": 16,
    }
    summary["exposure_measurements"], summary["mer_predictions"] = measurements, predictions
    save_json(root / "summary.json", summary)
    return summary
