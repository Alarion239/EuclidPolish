"""Archive measurements in explicit native and reference photometric units."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import binary_dilation, gaussian_filter

from euclid_polish.config import Config
from euclid_polish.io.checksums import file_sha256
from euclid_polish.io.fits_values import image_hdu
from euclid_polish.photometry import adu_per_s_to_electrons_factor

from . import BANDS, SCHEMA_VERSION
from .archive import DPDD, assert_aligned, image_product, read_json, save_json, utc_now
from .fits_access import sky_to_pixel
from .numerics import clustered_interval


def mer_conversion(header, band):
    """Resolve Q1 MER units by header plus product definition, never pixel values."""
    if header.get("DATASETR") != "Q1_R1" or header.get("FILTER", "").replace("NIR_", "") != band:
        raise ValueError("Product release/filter is not supported by the unit definition")
    unit = str(header.get("BUNIT", "")).strip().lower().replace(" ", "")
    allowed = {"adu/s", "adu/sec", "adus-1"} if band == "VIS" else {"electron", "electrons", "e-"}
    if unit and unit not in allowed:
        raise ValueError(f"Unexpected {band} MER unit: {unit!r}")
    zp = float(header.get("MAGZERO", np.nan))
    if not np.isfinite(zp):
        raise ValueError("Missing finite MAGZERO; photometric scale cannot be inferred")
    config = Config.get_band(band if band == "VIS" else band + "_E")
    factor = adu_per_s_to_electrons_factor(zp, config)
    return {
        "native_unit": unit or ("ADU/s" if band == "VIS" else "electrons"),
        "native_unit_evidence": "BUNIT header" if unit else DPDD + " (Q1 MER band-specific definition)",
        "magzero": zp,
        "comparison_unit": "reference-stack-equivalent electrons/pixel",
        "reference_zeropoint": config.sim_zeropoint_e,
        "science_factor": factor,
        "rms_factor": abs(factor),
        "variance_factor": factor * factor,
        "conversion": "canonical MAGZERO to configured reference-stack photometric scale",
        "meaning": "Photometric comparison scale; not a claim about the mosaic's collected electron count",
    }


def crop_to_patch(patch, arrays, header):
    """Cut the patch out of archive cutouts; a saved example is found again through its own WCS."""
    size = patch["size"]
    h, w = arrays[0].shape
    x0, y0 = (w - size) // 2, (h - size) // 2
    if patch.get("reference_wcs_header"):
        reference = fits.Header.fromstring(patch["reference_wcs_header"], sep="\n")
        x0, y0 = _shared_origin(WCS(reference), (0, 0), header)
    elif patch.get("legacy_example"):
        example = patch["legacy_example"]
        with fits.open(Path(example["source_file"]), memmap=True) as hdus:
            original = image_hdu(hdus, "VIS")
            oh, ow = original.shape
            ox = (ow - ow // 256 * 256) // 2 + 256 * example["patch_grid_column_zero_based"]
            oy = (oh - oh // 256 * 256) // 2 + 256 * example["patch_grid_row_zero_based"]
            x0, y0 = _shared_origin(WCS(original.header), (ox, oy), header)
    if min(x0, y0) < 0 or x0 + size > w or y0 + size > h:
        raise ValueError("Archive cutout does not cover the exact requested patch")
    cropped = [a[y0 : y0 + size, x0 : x0 + size] for a in arrays]
    output_header = header.copy()
    output_header["CRPIX1"] -= x0
    output_header["CRPIX2"] -= y0
    output_header["NAXIS1"], output_header["NAXIS2"] = size, size
    return cropped, output_header


def _shared_origin(reference, pixel, header):
    """Where ``pixel`` of the reference image lies in the image of ``header``, on the same pixel grid."""
    x, y = (float(value) for value in sky_to_pixel(
        WCS(header).celestial, reference.celestial.pixel_to_world(*pixel)))
    if max(abs(x - round(x)), abs(y - round(y))) > 0.001:
        raise ValueError("Saved example and downloaded science do not share a pixel grid")
    return round(x), round(y)


def robust_sigma_or_std(values: np.ndarray) -> float:
    """1.4826 × MAD of the finite values, falling back to their std."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return float("nan")
    median = float(np.median(finite))
    sigma = 1.4826 * float(np.median(np.abs(finite - median)))
    if np.isfinite(sigma) and sigma > 0.0:
        return sigma
    fallback = float(np.std(finite))
    return fallback if fallback > 0.0 else float("nan")


def source_masked_residual(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Data-derived source mask and plane-only background residual.

    A smoothed image is used only to *detect* compact sources.  Noise
    measurement is performed on the original pixels after an iteratively
    clipped constant-plus-plane fit, preserving the delivered MER covariance
    and power on the 0.25--8 arcsec range.
    """
    data = np.asarray(image, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"image must be 2-D, got {data.shape}")
    finite = np.isfinite(data)
    if np.count_nonzero(finite) < max(64, data.size // 4):
        raise ValueError("patch has too few finite pixels")
    fill = float(np.median(data[finite]))
    work = np.where(finite, data, fill)
    smooth_sigma = max(3.0, min(12.0, min(data.shape) / 24.0))
    detection_background = gaussian_filter(work, smooth_sigma, mode="reflect")
    detection_residual = work - detection_background
    first_sigma = robust_sigma_or_std(detection_residual[finite])
    if not np.isfinite(first_sigma) or first_sigma <= 0.0:
        raise ValueError("patch has degenerate background variance")
    # A lower positive threshold catches source wings; the symmetric high
    # threshold removes cosmic rays, zeroed saturation cores, and bad pixels.
    seeds = (
        (detection_residual > 4.0 * first_sigma)
        | (np.abs(detection_residual) > 8.0 * first_sigma)
        | ~finite
    )
    mask = binary_dilation(seeds, iterations=4)
    usable = ~mask
    if np.count_nonzero(usable) < max(64, data.size // 5):
        raise ValueError("Source mask leaves too few background pixels")
    yy, xx = np.indices(data.shape, dtype=np.float64)
    xx = (xx - 0.5 * (data.shape[1] - 1)) / max(1.0, data.shape[1] - 1)
    yy = (yy - 0.5 * (data.shape[0] - 1)) / max(1.0, data.shape[0] - 1)
    design = np.column_stack((
        np.ones(np.count_nonzero(finite)), xx[finite], yy[finite],
    ))
    values = work[finite]
    fit_usable = usable[finite].copy()
    coefficients = np.asarray([float(np.median(values[fit_usable])), 0.0, 0.0])
    for _ in range(5):
        if np.count_nonzero(fit_usable) < 64:
            break
        coefficients, *_ = np.linalg.lstsq(
            design[fit_usable], values[fit_usable], rcond=None,
        )
        fit_residual = values - design @ coefficients
        centre = float(np.median(fit_residual[fit_usable]))
        sigma = robust_sigma_or_std(fit_residual[fit_usable])
        if not np.isfinite(sigma) or sigma <= 0.0:
            break
        clipped = usable[finite] & (np.abs(fit_residual - centre) <= 5.0 * sigma)
        if np.array_equal(clipped, fit_usable):
            break
        fit_usable = clipped
    final_usable = np.zeros(data.shape, dtype=bool)
    final_usable[finite] = fit_usable
    mask = ~final_usable
    usable = final_usable
    plane = coefficients[0] + coefficients[1] * xx + coefficients[2] * yy
    residual = work - plane
    residual -= float(np.median(residual[usable]))
    return residual, mask


def legacy_measurement(science):
    """Source-masked robust background RMS, the method of the retired VIS calibration."""
    residual, mask = source_masked_residual(science)
    return float(robust_sigma_or_std(residual[~mask])), residual, mask


@dataclass(frozen=True)
class _PatchPixels:
    """The MER products of one patch and band, cropped, in native units and in electrons."""

    science: np.ndarray
    rms: np.ndarray
    flags: np.ndarray
    header: fits.Header
    conversion: dict[str, Any]

    @classmethod
    def load(cls, root: Path, patch: dict[str, Any], band: str) -> _PatchPixels:
        product = patch["mer"][band]
        raw, headers = zip(
            *(image_product(root, product[role]) for role in ("science", "rms", "flags")), strict=True
        )
        assert_aligned(headers, [a.shape for a in raw])
        conversion = mer_conversion(headers[0], band)
        # RMS is in the associated science's native units, even when it omits BUNIT.
        if headers[1].get("BUNIT") and headers[1].get("BUNIT") != headers[0].get("BUNIT"):
            raise ValueError("Science and RMS units conflict")
        (science, rms, flags), header = crop_to_patch(patch, raw, headers[0])
        pixels = cls(science, rms, flags.astype(np.int64) & 0xFFFFFFFF, header, conversion)
        if pixels.valid.sum() < 64:
            raise ValueError("Insufficient documented valid coverage")
        return pixels

    @property
    def valid(self) -> np.ndarray:
        return np.isfinite(self.science) & np.isfinite(self.rms) & (self.rms > 0) & ((self.flags & 1) == 0)

    @property
    def science_e(self) -> np.ndarray:
        return self.science.astype(float) * self.conversion["science_factor"]

    @property
    def rms_e(self) -> np.ndarray:
        return self.rms.astype(float) * self.conversion["science_factor"]


def _compare_estimators(pixels: _PatchPixels, sigma: float, mask: np.ndarray) -> dict[str, Any]:
    """The masked scatter ``sigma`` next to the official RMS map."""
    valid, science, rms_e = pixels.valid, pixels.science, pixels.rms_e
    rms_on_legacy = rms_e[valid & ~mask]
    return {
        "status": "measured",
        "conversion": pixels.conversion,
        "legacy_mad": sigma,
        "legacy_mask_fraction": float(mask.mean()),
        "official_rms_median_native": float(np.median(pixels.rms[valid])),
        "official_rms_median": float(np.median(rms_e[valid])),
        "official_rms_rms": float(np.sqrt(np.mean(rms_e[valid] ** 2))),
        "official_rms_median_on_legacy_pixels": float(np.median(rms_on_legacy))
        if rms_on_legacy.size
        else None,
        "mad_to_total_rms_ratio": float(sigma / np.median(rms_e[valid])),
        "ratio_caveat": "Different estimands: masked residual scatter versus total pixel uncertainty",
        "science_median_native": float(np.median(science[valid])),
        "science_p99_native": float(np.quantile(science[valid], 0.99)),
        "valid_fraction": float(valid.mean()),
        "flagged_fraction": float((pixels.flags != 0).mean()),
        "invalid_bit_policy": "Exclude documented INVALID bit 0; retain ordinary source flags",
        "flag_value_counts": {
            str(k): int(v) for k, v in zip(*np.unique(pixels.flags, return_counts=True), strict=True)
        },
        "mer_combination": pixels.header.get("COMBINET"),
        "mer_resampling": pixels.header.get("RESAMPT1"),
    }


def _check_saved_example(
    root: Path, patch: dict[str, Any], science_e: np.ndarray, sigma: float
) -> dict[str, Any]:
    """Compare the pixels and the scatter with the example that the repository saved earlier."""
    saved = patch["legacy_example"]["saved_sigma_e_per_pixel"]
    path = root / patch["example_array"]
    if patch.get("example_array_sha256") and file_sha256(path) != patch["example_array_sha256"]:
        raise ValueError("Saved example reference checksum mismatch")
    with np.load(path) as old:
        identical = np.allclose(science_e, old["original_e"], rtol=1e-8, atol=1e-8, equal_nan=True)
    passed = bool(identical and np.isclose(sigma, saved, rtol=1e-8, atol=1e-8))
    check: dict[str, Any] = {
        "saved_example": {
            "saved_mad": saved,
            "recomputed_mad": sigma,
            "relative_error": abs(sigma / saved - 1),
            "pixels_match_saved": bool(identical),
            "passed": passed,
        }
    }
    if not passed:
        check["example_discrepancy"] = "Saved values not reproduced; discrepancy retained"
    return check


def _measure_patch(root: Path, patch: dict[str, Any], band: str) -> dict[str, Any]:
    """One row of the MER comparison; the arrays behind it go to ``arrays/``."""
    result: dict[str, Any] = {
        "patch_id": patch["patch_id"],
        "sample_id": patch["sample_id"],
        "field": patch["field"],
        "kind": patch["kind"],
        "band": band,
        "ra": patch["ra"],
        "dec": patch["dec"],
        "ancestry": sorted({r["observationid"] for r in patch.get("ancestry", [])}),
        "official_uncertainty_kind": "total; includes source photon noise",
        "background_source_decomposition": "unavailable: separate variance components not supplied",
        "coverage": "exact per-pixel contributing exposure count unavailable in MER products",
    }
    product = patch.get("mer", {}).get(band, {})
    if product.get("status") != "verified":
        result["status"] = product.get("status", "unavailable: not acquired")
        return result
    try:
        pixels = _PatchPixels.load(root, patch, band)
        sigma, residual, mask = legacy_measurement(pixels.science_e)
        result.update(_compare_estimators(pixels, sigma, mask))
        if band == "VIS" and patch.get("legacy_example"):
            result.update(_check_saved_example(root, patch, pixels.science_e, sigma))
        path = root / "arrays" / f"{patch['patch_id']}_{band}_mer.npz"
        np.savez_compressed(
            path,
            science_native=pixels.science,
            rms_native=pixels.rms,
            science=pixels.science_e,
            official_rms=pixels.rms_e,
            flags=pixels.flags,
            valid=pixels.valid,
            legacy_residual=residual,
            legacy_mask=mask,
            wcs_header=np.array(pixels.header.tostring(sep="\n")),
        )
        result["arrays"] = str(path.relative_to(root))
        result["arrays_sha256"] = file_sha256(path)
    except (ValueError, KeyError, OSError) as exc:
        result["status"] = "unavailable: " + str(exc)
    return result


def _four_band_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Cluster-bootstrap means of the central pointings, per band and field."""
    summaries: dict[str, Any] = {}
    for band in BANDS:
        rows = [
            r for r in results if r["band"] == band and r["kind"] == "central" and r["status"] == "measured"
        ]
        summaries[band] = {"measured_pointings": len(rows)}
        for field in ("EDF-N", "EDF-S", "EDF-F", "all"):
            selected = [r for r in rows if field == "all" or r["field"] == field]
            summaries[band][field] = {
                key: clustered_interval([r[key] for r in selected], [r["ancestry"] for r in selected])
                for key in ("legacy_mad", "official_rms_median", "mad_to_total_rms_ratio")
            }
    return summaries


#: Keys of the summary that the exposure stage writes; a new MER measurement keeps them.
_EXPOSURE_KEYS = (
    "exposure_measurements",
    "mer_predictions",
    "exposure_measured_at",
    "exposure_processing_parameters",
)


def measure_mer(root: str | Path) -> dict[str, Any]:
    """Measure every patch and band of the manifest, and write ``summary.json``."""
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    (root / "arrays").mkdir(exist_ok=True)
    results = [_measure_patch(root, patch, band) for patch in manifest["patches"] for band in BANDS]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "measured_at": utc_now(),
        "manifest_sha256": file_sha256(root / "manifest.json"),
        "code_sha256": file_sha256(__file__),
        "diagnostic_amplitude_target": 0.05,
        "mer_measurements": results,
        "four_band_summary": _four_band_summary(results),
        "exposure_measurements": [],
        "mer_predictions": [],
        "assessment_complete": False,
    }
    save_json(root / "manifests" / (payload["manifest_sha256"] + ".json"), manifest)
    existing = root / "summary.json"
    if existing.exists():
        previous = read_json(existing)
        payload.update({key: previous[key] for key in _EXPOSURE_KEYS if key in previous})
    save_json(existing, payload)
    return payload


def select_validation(root):
    root = Path(root)
    manifest, summary = read_json(root / "manifest.json"), read_json(root / "summary.json")
    rows = [
        r
        for r in summary["mer_measurements"]
        if r["band"] == "VIS"
        and r["kind"] == "central"
        and r["status"] == "measured"
        and r["sample_id"] != 31
    ]
    selection = []
    for field in ("EDF-N", "EDF-S", "EDF-F"):
        candidates = sorted(
            (r for r in rows if r["field"] == field), key=lambda r: (r["official_rms_median"], r["sample_id"])
        )
        if len(candidates) < 3:
            raise ValueError(f"Need at least three verified distinct {field} pointings before selection")
        for label, row in zip(
            ("low", "median", "high"),
            (candidates[0], candidates[len(candidates) // 2], candidates[-1]),
            strict=True,
        ):
            selection.append(
                {
                    "patch_id": row["patch_id"],
                    "sample_id": row["sample_id"],
                    "field": field,
                    "stratum": label,
                    "selection_vis_rms": row["official_rms_median"],
                }
            )
    stress = next(p for p in manifest["patches"] if p["kind"] == "extreme")
    selection.append(
        {
            "patch_id": stress["patch_id"],
            "sample_id": stress["sample_id"],
            "field": stress["field"],
            "stratum": "bright-star stress case",
        }
    )
    manifest["validation_selection"] = selection
    manifest["validation_selection_rule"] = (
        "Official VIS RMS median in central patch; median uses upper "
        "middle order statistic; sample 31 reserved for separate stress "
        "case"
    )
    save_json(root / "manifest.json", manifest)
    return selection
