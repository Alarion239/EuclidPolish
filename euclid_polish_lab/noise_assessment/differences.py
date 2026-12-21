"""Measure same-band exposure differences, and predict the noise of a median stack."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import sparse
from scipy.ndimage import map_coordinates

from euclid_polish.io.checksums import file_sha256

from . import BANDS
from .archive import read_json, save_json, utc_now
from .fits_access import sky_to_pixel
from .numerics import (
    PropagatedNoise,
    bilinear_operator,
    convolution_operator,
    difference_measurement,
    median_prediction,
)

#: Version of the pair measurement. The fingerprint of every pair contains it, so a pair that is already
#: measured is not measured again. Increase it when, and only when, a change alters a measured number.
MEASUREMENT_VERSION = 1

#: The first saved measurements of version 1 have the hashes of two source files in their fingerprints, in the
#: place of the version number.
_FIRST_SOURCES = {
    "exposures.py": "323ddcd28895ed47cafaf7bca1ede8aa86cd1d761ac0698ab21b3a99b526b102",
    "numerics.py": "f0acd48ee274c363fa5bef3ddc23d2c58c6fafa84e5d0da7383348846b0d1890",
}

#: Side of the spatial blocks that the bootstrap of one pair resamples.
BLOCK_SIZE_PIXELS = 16


def target_wcs(ra: float, dec: float, size: int, pixel_scale: float) -> WCS:
    """A north-up tangent-plane grid centered on a position; ``pixel_scale`` in arcseconds."""
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [(size + 1) / 2, (size + 1) / 2]
    wcs.wcs.crval = [ra, dec]
    wcs.wcs.cdelt = [-pixel_scale / 3600, pixel_scale / 3600]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


@dataclass(frozen=True)
class TransformedExposure:
    """One exposure, background-subtracted and calibrated, on the output grid."""

    values: np.ndarray
    noise: PropagatedNoise
    covered: np.ndarray
    psf: np.ndarray
    description: dict[str, Any]


@dataclass(frozen=True)
class _PixelMapping:
    """Native pixel coordinates of every output pixel, with their local derivatives."""

    x: np.ndarray
    y: np.ndarray
    jacobian: np.ndarray

    @classmethod
    def between(cls, native_wcs: WCS, output_wcs: WCS, shape: tuple[int, int]) -> _PixelMapping:
        yy, xx = np.indices(shape)
        x, y = sky_to_pixel(native_wcs, output_wcs.pixel_to_world(xx, yy))
        # Local Jacobian of the ACTUAL WCS transformation, including distortion.
        dxdy, dxdx = np.gradient(x)
        dydy, dydx = np.gradient(y)
        return cls(x, y, np.array([[dxdx, dxdy], [dydx, dydy]]))

    @property
    def area(self) -> np.ndarray:
        """Native pixels per output pixel."""
        (dxdx, dxdy), (dydx, dydy) = self.jacobian
        return np.abs(dxdx * dydy - dxdy * dydx)

    def resampled_psf(self, psf: np.ndarray, sampling: float, native_shape: tuple[int, int]) -> np.ndarray:
        """The supplied effective PSF as a kernel on the output grid, at the patch center.

        PSFEx models already include the detector response, so it is not integrated a second time.
        """
        shape = self.x.shape
        cy, cx = np.array(shape) // 2
        radius = (
            int(np.ceil(
                max(psf.shape) / sampling
                / np.linalg.svd(self.jacobian[:, :, cy, cx], compute_uv=False).min() / 2
            )) + 1
        )
        if radius >= min(cx, cy):
            raise ValueError("Output patch is too small for the supplied PSF support")
        ny, nx = np.indices(native_shape, dtype=float)
        px = (nx - self.x[cy, cx]) * sampling + (psf.shape[1] - 1) / 2
        py = (ny - self.y[cy, cx]) * sampling + (psf.shape[0] - 1) / 2
        native_psf = map_coordinates(psf, [py, px], order=1, mode="constant", cval=0, prefilter=False)
        geometric, _ = bilinear_operator(native_shape, self.x, self.y)
        response = (geometric @ native_psf.ravel()).reshape(shape) * self.area
        kernel = response[cy - radius : cy + radius + 1, cx - radius : cx + radius + 1].copy()
        if kernel.sum() <= 0:
            raise ValueError("PSF transformation has no positive normalization")
        return kernel / kernel.sum()


def load_transformed(
    root: Path, exposure: dict[str, Any], output_wcs: WCS, shape: tuple[int, int]
) -> TransformedExposure:
    """Map a saved native exposure to the output grid, with the covariance that the mapping induces."""
    path = root / exposure["arrays"]
    if file_sha256(path) != exposure["arrays_sha256"]:
        raise ValueError("Exposure array checksum mismatch")
    with np.load(path) as arrays:
        science, rms, flags, bg = (arrays[k] for k in ("science", "rms", "flags", "background"))
        psf = arrays["psf"]
        native_wcs = WCS(fits.Header.fromstring(str(arrays["wcs_header"]), sep="\n")).celestial
    mapping = _PixelMapping.between(native_wcs, output_wcs, shape)
    valid = np.isfinite(science + bg + rms) & (rms > 0) & ((flags & 1) == 0)
    matrix, covered = bilinear_operator(science.shape, mapping.x, mapping.y, valid)
    area = mapping.area
    matrix = sparse.diags(area.ravel() * exposure["conversion"]["science_factor"]) @ matrix
    return TransformedExposure(
        values=np.asarray(matrix @ np.where(valid, science - bg, 0).ravel()).reshape(shape),
        noise=PropagatedNoise(matrix.tocsr(), np.where(valid, rms * rms, 0), shape),
        covered=covered,
        psf=mapping.resampled_psf(psf, exposure["psf"]["oversampling"], science.shape),
        description={
            "pixel_area_factor_range": [float(area.min()), float(area.max())],
            "psf_resampling": "Supplied effective PSF sampled on native pixels, then propagated "
            "with actual bilinear weights and interpolation phase at patch "
            "center",
            "native_covariance": "Not supplied; diagonal native RMS model. Induced covariance "
            "retained exactly.",
        },
    )


def convolved(exposure: TransformedExposure, kernel: np.ndarray) -> TransformedExposure:
    """The exposure after a convolution with ``kernel``; pixels whose footprint is incomplete drop out."""
    shape = exposure.noise.shape
    operator, covered = convolution_operator(shape, kernel, exposure.covered)
    return replace(
        exposure,
        values=(operator @ exposure.values.ravel()).reshape(shape),
        noise=PropagatedNoise(
            (operator @ exposure.noise.operator).tocsr(), exposure.noise.native_variance, shape
        ),
        covered=covered,
    )


def pair_fingerprints(first: dict[str, Any], second: dict[str, Any], size: int) -> tuple[str, ...]:
    """Identities of a measurement: the arrays, their calibration, the output size and the version.

    A new measurement is saved under the first one. A measurement saved under any of them is the same.
    """
    made_by: list[dict[str, Any]] = [{"measurement_version": MEASUREMENT_VERSION}]
    if MEASUREMENT_VERSION == 1:
        made_by.append({"code": _FIRST_SOURCES})
    inputs = {
        "inputs": [first["arrays_sha256"], second["arrays_sha256"]],
        "size": size,
        "conversions": [first["conversion"], second["conversion"]],
    }
    return tuple(
        hashlib.sha256(json.dumps({**inputs, **version}, sort_keys=True).encode()).hexdigest()
        for version in made_by
    )


def _files_unchanged(root: Path, record: dict[str, Any]) -> bool:
    files = [(record["arrays"], record["arrays_sha256"]), *record.get("operators", {}).items()]
    return all((root / path).exists() and file_sha256(root / path) == checksum for path, checksum in files)


def _measure_pair(
    root: Path, stem: str, pair: tuple[dict[str, Any], dict[str, Any]], wcs: WCS, size: int
) -> dict[str, Any]:
    """Difference of two exposures, each convolved with the PSF of the other; writes the arrays to disk."""
    shape = (size, size)
    first, second = (load_transformed(root, exposure, wcs, shape) for exposure in pair)
    matched_first, matched_second = convolved(first, second.psf), convolved(second, first.psf)
    statistics, arrays = difference_measurement(
        matched_first.values,
        matched_second.values,
        matched_first.noise,
        matched_second.noise,
        matched_first.covered & matched_second.covered,
        pair[0]["input_exposure_ids"],
        pair[1]["input_exposure_ids"],
        block=BLOCK_SIZE_PIXELS,
    )
    path = root / "arrays" / (stem + ".npz")
    np.savez_compressed(
        path,
        **arrays,
        aligned_a=first.values,
        aligned_b=second.values,
        matched_a=matched_first.values,
        matched_b=matched_second.values,
        psf_a=first.psf,
        psf_b=second.psf,
        native_variance_a=matched_first.noise.native_variance,
        native_variance_b=matched_second.noise.native_variance,
    )
    operators = {
        root / "arrays" / f"{stem}_operator_{name}.npz": exposure.noise.operator
        for name, exposure in (("a", matched_first), ("b", matched_second))
    }
    for operator_path, operator in operators.items():
        sparse.save_npz(operator_path, operator)
    enough = statistics["n_valid"] >= 64
    return {
        "status": "measured" if enough else "unavailable",
        "statistics": statistics,
        "arrays": str(path.relative_to(root)),
        "arrays_sha256": file_sha256(path),
        "operators": {str(p.relative_to(root)): file_sha256(p) for p in operators},
        "transformations": [first.description, second.description],
        "psf_limits": [exposure["psf"]["spatial_model_limit"] for exposure in pair],
        "source_masking": "none; only documented invalid pixels and transformation borders excluded",
        **({} if enough else {"reason": statistics["reason"]}),
    }


class _ExposureMeasurement:
    """Measures pointing after pointing, and saves the summary after each result."""

    def __init__(self, root: Path, *, draws: int, size: int) -> None:
        self.root, self.draws, self.size = root, draws, size
        self.summary = read_json(root / "summary.json")
        self.pairs: list[dict[str, Any]] = []
        self.predictions: list[dict[str, Any]] = []
        self._previous = {
            record.get("measurement_fingerprint"): record
            for record in self.summary.get("exposure_measurements", [])
            if record.get("status") == "measured"
        }

    def save(self) -> None:
        self.summary["exposure_measurements"] = self.pairs
        self.summary["mer_predictions"] = self.predictions
        save_json(self.root / "summary.json", self.summary)

    def measure_band(self, patch: dict[str, Any], pointing: dict[str, Any], band: str) -> None:
        exposures = [e for e in pointing["bands"].get(band, {}).values() if e.get("status") == "acquired"]
        exposures.sort(key=lambda e: (-e["conversion"]["exptime_s"], e["input_exposure_ids"][0]))
        base = {
            "patch_id": patch["patch_id"],
            "sample_id": patch["sample_id"],
            "field": patch["field"],
            "band": band,
            "stratum": pointing["selection"]["stratum"],
            "native_exposure_count": len(exposures),
        }
        if len(exposures) < 2:
            self.pairs.append(
                {
                    **base,
                    "status": "unavailable",
                    "reason": "Fewer than two fully acquired independent exposures",
                }
            )
            return
        scale = 0.1 if band == "VIS" else 0.3
        wcs = target_wcs(patch["ra"], patch["dec"], self.size, scale)
        # Disjoint adjacent pairs after sorting by time: no pair reuses a frame.
        for index, pair in enumerate(zip(exposures[::2], exposures[1::2], strict=False)):
            self._add_pair({**base, "pair_index": index}, pair, wcs, scale)
        # An exact MER replica requires LayersStorage: association with a
        # tile alone does not establish which exposures survived MER cuts.
        self.predictions.append({**base, **self._predict_median(patch, band, exposures)})
        self.save()

    def _add_pair(
        self, base: dict[str, Any], pair: tuple[dict[str, Any], dict[str, Any]], wcs: WCS, scale: float
    ) -> None:
        fingerprints = pair_fingerprints(*pair, self.size)
        saved = next((self._previous[key] for key in fingerprints if key in self._previous), None)
        if saved is not None and _files_unchanged(self.root, saved):
            self.pairs.append(saved)
            return
        name = f"{base['patch_id']} {base['band']} pair {base['pair_index']}"
        record = {
            **base,
            "input_exposure_ids": pair[0]["input_exposure_ids"] + pair[1]["input_exposure_ids"],
            "exptime_s": [exposure["conversion"]["exptime_s"] for exposure in pair],
            "pixel_scale_arcsec": scale,
            "pairing": "Disjoint pairs, descending exposure time then product URL",
            "measurement_fingerprint": fingerprints[0],
        }
        try:
            stem = f"{base['patch_id']}_{base['band']}_pair{base['pair_index']}"
            record.update(_measure_pair(self.root, stem, pair, wcs, self.size))
            if base["band"] == "VIS":
                record["certification"] = "provisional: VIS PSF grid coordinates not verified"
        except (ValueError, KeyError, OSError) as exc:
            record.update({"status": "unavailable", "reason": str(exc)})
        self.pairs.append(record)
        print(f"Difference {name}: {record['status']}", flush=True)
        self.save()

    def _predict_median(
        self, patch: dict[str, Any], band: str, exposures: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Monte Carlo variance of the median of all exposures, on the MER grid."""
        shape = (self.size, self.size)
        wcs = target_wcs(patch["ra"], patch["dec"], self.size, 0.1)
        try:
            transformed = [load_transformed(self.root, e, wcs, shape) for e in exposures]
            metadata, variance = median_prediction(
                [t.noise for t in transformed],
                [t.values for t in transformed],
                [t.covered for t in transformed],
                draws=self.draws,
            )
        except ValueError as exc:
            return {"status": "unavailable", "reason": str(exc)}
        path = self.root / "arrays" / f"{patch['patch_id']}_{band}_median_prediction.npz"
        np.savez_compressed(
            path,
            predicted_variance=variance,
            coverage_count=np.sum([t.covered for t in transformed], axis=0),
        )
        return {
            **metadata,
            "status": "conditional prediction",
            "arrays": str(path.relative_to(self.root)),
            "arrays_sha256": file_sha256(path),
            "input_exposure_ids": [e["input_exposure_ids"][0] for e in exposures],
            "exptime_s": [e["conversion"]["exptime_s"] for e in exposures],
            "limit": "Exact MER contributing layers/rejection metadata unavailable; "
            "median of retrieved candidates, not a verified MER reproduction",
            "signal_model": "Observed background-subtracted exposures held fixed in Monte "
            "Carlo; noisy signal template limitation",
        }


def measure_exposures(root: str | Path, draws: int = 512, size: int = 80) -> dict[str, Any]:
    """Measure disjoint exposure pairs and predict the median stack, for every selected pointing.

    Parameters
    ----------
    root : path
        Directory of the assessment, with ``manifest.json``, ``exposures.json`` and ``summary.json``.
    draws : int, default 512
        Monte Carlo draws of each median prediction.
    size : int, default 80
        Side of the output grid in pixels.

    Returns
    -------
    dict
        The content of ``summary.json``. Pairs whose fingerprint and files did not change keep their saved
        measurement.
    """
    if not 48 <= size <= 96 or draws < 32:
        raise ValueError("Use 48–96 output pixels to bound covariance memory, and at least 32 MC draws")
    root = Path(root)
    manifest, exposures = read_json(root / "manifest.json"), read_json(root / "exposures.json")
    patches = {patch["patch_id"]: patch for patch in manifest["patches"]}
    selected = {r["patch_id"] for r in manifest.get("validation_selection", [])}
    measurement = _ExposureMeasurement(root, draws=draws, size=size)
    for patch_id, pointing in exposures["pointings"].items():
        if selected and patch_id not in selected:
            continue
        for band in BANDS:
            measurement.measure_band(patches[patch_id], pointing, band)
    measurement.summary["exposure_measured_at"] = utc_now()
    measurement.summary["exposure_processing_parameters"] = {
        "output_size": size,
        "draws": draws,
        "measurement_version": MEASUREMENT_VERSION,
        "block_size_pixels": BLOCK_SIZE_PIXELS,
    }
    measurement.save()
    return measurement.summary
