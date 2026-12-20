"""What the cached cones of Euclid sources measure: brightness, size, color and aperture growth."""

from __future__ import annotations

import csv
import hashlib
import heapq
from collections.abc import Callable
from typing import Any

import numpy as np

from euclid_polish.io.tolerant import read_json
from euclid_polish.photometry import uJy_to_ab_mag
from euclid_polish.population.census.files import euclid_catalog_meta_path, euclid_catalog_path
from euclid_polish.population.distributions.curves import (
    COLOR_EDGES,
    COLOR_PANELS,
    LOG_RADIUS_EDGES,
    MAG_EDGES,
    brightness_curve,
    density_curve,
    radius_curve,
)
from euclid_polish.sky.observation.calibration_release import active_release

#: Matches the colour+SFR fit: below this VIS 2FWHM S/N the denominator of
#: the flux ratio sits at its own noise level and the colour is meaningless.
COLOR_VIS_SNR_FLOOR = 5.0
APERTURE_SIZE_EDGES = np.asarray([
    0.0, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0,
])
APERTURE_DELTA_MAG_EDGES = np.linspace(-1.0, 4.0, 251)
APERTURE_SCATTER_MAG_EDGES = np.arange(14.0, 30.0001, 0.5)
APERTURE_SCATTER_PER_MAG_BIN = 250
MER_BRIGHTNESS_SERIES = {
    "mer_vis_1fwhm": (
        "flux_vis_1fwhm_aper_uJy", "VIS · 1 FWHM", "1-FWHM diameter aperture",
    ),
    "mer_vis_2fwhm": (
        "flux_vis_2fwhm_aper_uJy", "VIS · 2 FWHM", "2-FWHM diameter aperture",
    ),
    "mer_vis_3fwhm": (
        "flux_vis_3fwhm_aper_uJy", "VIS · 3 FWHM", "3-FWHM diameter aperture",
    ),
    "mer_vis_4fwhm": (
        "flux_vis_4fwhm_aper_uJy", "VIS · 4 FWHM", "4-FWHM diameter aperture",
    ),
    "mer_vis_kron": (
        "flux_detection_total_uJy", "VIS detection · Kron", "Kron total aperture",
    ),
    "mer_vis_sersic": (
        "flux_vis_sersic_uJy", "VIS · S\u00e9rsic", "S\u00e9rsic-model total",
    ),
}


def _empirical_five_sigma_boundary(
    limiting_magnitudes: np.ndarray,
) -> dict[str, Any] | None:
    """Summarize the reported MER 2-FWHM flux errors as a depth band."""
    values = np.asarray(limiting_magnitudes, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    lower, median, upper = np.percentile(values, [16.0, 50.0, 84.0])
    return {
        "kind": "empirical_5sigma",
        "magnitude": float(median),
        "lower_magnitude": float(lower),
        "upper_magnitude": float(upper),
        "snr": 5.0,
        "sample_size": int(values.size),
        "estimator": "5 × MER FLUXERR_VIS_2FWHM_APER",
        "selection": (
            "cached MER rows with SPURIOUS_PROB <= 0.5, "
            "0 <= POINT_LIKE_PROB <= 1, and PHZ_GAL_PROB >= 0.5"
        ),
        "caveat": (
            "Per-object reported-flux-error distribution; this is an empirical "
            "noise limit for the selected 2-FWHM aperture sample, not an "
            "extended-galaxy completeness guarantee."
        ),
    }


def _histogram_quantile(
    histogram: np.ndarray, edges: np.ndarray, probability: float,
) -> list[float | None]:
    """Approximate row-wise quantiles from a compact weighted histogram."""
    centers = 0.5 * (edges[:-1] + edges[1:])
    output: list[float | None] = []
    for row in np.asarray(histogram, dtype=np.float64):
        total = float(np.sum(row))
        if total <= 0.0:
            output.append(None)
            continue
        cumulative = np.cumsum(row)
        output.append(float(np.interp(probability * total, cumulative, centers)))
    return output


def _aperture_growth_payload(
    histograms: dict[str, np.ndarray], weighted_count: dict[str, np.ndarray],
) -> dict[str, Any]:
    curves = {}
    for key, histogram in histograms.items():
        curves[key] = {
            "p16": _histogram_quantile(histogram, APERTURE_DELTA_MAG_EDGES, 0.16),
            "median": _histogram_quantile(histogram, APERTURE_DELTA_MAG_EDGES, 0.50),
            "p84": _histogram_quantile(histogram, APERTURE_DELTA_MAG_EDGES, 0.84),
            "weighted_count": weighted_count[key].tolist(),
        }
    return {
        "x": (0.5 * (APERTURE_SIZE_EDGES[:-1] + APERTURE_SIZE_EDGES[1:])).tolist(),
        "x_edges": APERTURE_SIZE_EDGES.tolist(),
        "x_label": "circularized MER radius / local PSF FWHM",
        "y_label": "smaller/reference aperture magnitude difference",
        "selection": (
            "probability-weighted nonstellar sources with VIS 4-FWHM S/N >= 10; "
            "Kron comparison additionally requires VIS detection and "
            "DET_QUALITY_FLAG = 0"
        ),
        "interpretation": (
            "positive values mean the smaller aperture is fainter and misses "
            "flux relative to the named reference; neither Kron nor Sérsic is "
            "treated as exact ground truth"
        ),
        "curves": curves,
    }


def _aperture_scatter_payload(
    samples: list[tuple[float, str, tuple[float, ...]]],
) -> dict[str, Any]:
    """Return compact column arrays for the interactive aperture ladder."""
    ordered = [sample for _priority, _object_id, sample in sorted(
        samples, key=lambda item: (item[2][3], item[0], item[1]),
    )]
    array = np.asarray(ordered, dtype=np.float64)
    if array.size == 0:
        array = np.empty((0, 7), dtype=np.float64)
    return {
        "count": int(len(array)),
        "magnitudes": {
            f"f{index + 1}": array[:, index].tolist()
            for index in range(4)
        },
        "growth": {
            f"g{index + 1}": array[:, index + 4].tolist()
            for index in range(3)
        },
        "definitions": {
            "g1": "m1 - m4 = -2.5 log10(F1 / F4)",
            "g2": "m2 - m4 = -2.5 log10(F2 / F4)",
            "g3": "m3 - m4 = -2.5 log10(F3 / F4)",
        },
        "selection": (
            "MER EXTENDED_FLAG galaxies plus otherwise unclassified sources "
            "with PHZ_GAL_PROB >= 0.5; SPURIOUS_PROB <= 0.5, positive VIS "
            "F1-F4 fluxes, and VIS F4 S/N >= 10; deterministic sample "
            f"capped at {APERTURE_SCATTER_PER_MAG_BIN} objects per 0.5-mag "
            "F4 bin"
        ),
    }


def read_census(parameters: dict[str, Any], progress: Callable[[int, int, str], None]) -> dict[str, Any]:
    path = euclid_catalog_path()
    meta = read_json(euclid_catalog_meta_path()) or {}
    area = float(meta.get("area_arcmin2") or 0.0)
    if not path.is_file() or area <= 0:
        return {"available": False, "detail": "Query Euclid MER + PHZ to create the catalogue cache."}

    mag = np.zeros(len(MAG_EDGES) - 1)
    radius = np.zeros(len(LOG_RADIUS_EDGES) - 1)
    color_histograms = {
        key: np.zeros(len(COLOR_EDGES) - 1)
        for key, _label, _numerator, _denominator, _synthetic in COLOR_PANELS
    }
    aperture_keys = (
        "1fwhm_minus_4fwhm", "2fwhm_minus_4fwhm",
        "3fwhm_minus_4fwhm", "4fwhm_minus_kron",
        "4fwhm_minus_sersic",
    )
    aperture_histograms = {
        key: np.zeros((
            len(APERTURE_SIZE_EDGES) - 1,
            len(APERTURE_DELTA_MAG_EDGES) - 1,
        ))
        for key in aperture_keys
    }
    aperture_counts = {
        key: np.zeros(len(APERTURE_SIZE_EDGES) - 1)
        for key in aperture_keys
    }
    aperture_scatter_heaps: list[list[tuple[int, str, tuple[float, ...]]]] = [
        [] for _ in range(len(APERTURE_SCATTER_MAG_EDGES) - 1)
    ]
    brightness_magnitudes = {key: [] for key in MER_BRIGHTNESS_SERIES}
    brightness_weights = {key: [] for key in MER_BRIGHTNESS_SERIES}
    vis_2fwhm_five_sigma_limits: list[float] = []
    radius_values = {
        key: []
        for key in (
            "euclid_detection", "euclid_kron", "euclid_sersic_re",
        )
    }
    radius_weights = {key: [] for key in radius_values}
    rows = 0
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        has_sersic_re = {
            "morph_sersic_vis_radius_arcsec",
            "morph_sersic_visnir_flags",
        }.issubset(reader.fieldnames or ())
        for row in reader:
            rows += 1
            try:
                point = float(row.get("point_like_prob", "nan"))
                spurious = float(row.get("spurious_prob", "nan"))
            except ValueError:
                continue
            if not (np.isfinite(point) and 0 <= point <= 1 and np.isfinite(spurious) and spurious <= 0.5):
                continue
            try:
                gal_weight = float(row.get("phz_gal_prob", "nan"))
            except ValueError:
                gal_weight = np.nan
            if np.isfinite(gal_weight) and gal_weight >= 0.5:
                try:
                    flux_error = float(row.get(
                        "fluxerr_vis_2fwhm_aper_uJy", "nan",
                    ))
                except ValueError:
                    flux_error = np.nan
                if np.isfinite(flux_error) and flux_error > 0.0:
                    limiting_magnitude = float(uJy_to_ab_mag(5.0 * flux_error))
                    if np.isfinite(limiting_magnitude):
                        vis_2fwhm_five_sigma_limits.append(limiting_magnitude)
            try:
                magnitude = float(row.get("mag_vis", "nan"))
            except ValueError:
                continue
            mer_weight = 1.0 - point
            if np.isfinite(magnitude):
                mag += np.histogram([magnitude], MAG_EDGES, weights=[mer_weight])[0]
            for brightness_key, (column, _label, _estimator) in MER_BRIGHTNESS_SERIES.items():
                if brightness_key == "mer_vis_kron":
                    try:
                        vis_detection = float(row.get("vis_det", "nan"))
                        detection_quality = float(row.get("det_quality_flag", "nan"))
                    except ValueError:
                        continue
                    if vis_detection != 1.0 or detection_quality != 0.0:
                        continue
                try:
                    direct_flux = float(row.get(column, "nan"))
                except ValueError:
                    continue
                if np.isfinite(direct_flux) and direct_flux > 0.0:
                    direct_magnitude = float(uJy_to_ab_mag(direct_flux))
                    if np.isfinite(direct_magnitude):
                        brightness_magnitudes[brightness_key].append(direct_magnitude)
                        brightness_weights[brightness_key].append(mer_weight)
            try:
                semimajor = float(row.get("semimajor_axis", "nan"))
                ellipticity = float(row.get("ellipticity", "nan"))
            except ValueError:
                semimajor = ellipticity = np.nan
            circularized = 0.1 * semimajor * np.sqrt(max(0.0, 1.0 - ellipticity))
            if np.isfinite(circularized) and circularized > 0:
                radius += np.histogram([np.log10(circularized)], LOG_RADIUS_EDGES, weights=[mer_weight])[0]
            detection_radius = 0.1 * semimajor
            if np.isfinite(detection_radius) and detection_radius > 0.0:
                radius_values["euclid_detection"].append(detection_radius)
                radius_weights["euclid_detection"].append(mer_weight)
            try:
                kron_radius = float(row.get("kron_radius", "nan"))
            except ValueError:
                kron_radius = np.nan
            kron_radius_arcsec = 0.1 * kron_radius
            if np.isfinite(kron_radius_arcsec) and kron_radius_arcsec > 0.0:
                radius_values["euclid_kron"].append(kron_radius_arcsec)
                radius_weights["euclid_kron"].append(mer_weight)
            try:
                sersic_re_arcsec = float(row.get(
                    "morph_sersic_vis_radius_arcsec", "nan",
                ))
                sersic_flags = float(row.get(
                    "morph_sersic_visnir_flags", "nan",
                ))
            except ValueError:
                sersic_re_arcsec = sersic_flags = np.nan
            if (
                active_release().sersic_flags_ok(sersic_flags)
                and np.isfinite(sersic_re_arcsec)
                and sersic_re_arcsec > 0.0
                and np.isfinite(gal_weight)
                and 0.0 < gal_weight <= 1.0
            ):
                radius_values["euclid_sersic_re"].append(sersic_re_arcsec)
                radius_weights["euclid_sersic_re"].append(gal_weight)

            try:
                fwhm = float(row.get("fwhm", "nan"))
                flux4 = float(row.get("flux_vis_4fwhm_aper_uJy", "nan"))
                error4 = float(row.get("fluxerr_vis_4fwhm_aper_uJy", "nan"))
            except ValueError:
                fwhm = flux4 = error4 = np.nan
            try:
                phz_galaxy_probability = float(row.get("phz_gal_prob", "nan"))
            except ValueError:
                phz_galaxy_probability = np.nan
            is_galaxy = row.get("type") == "galaxy" or (
                row.get("type") == "unknown"
                and np.isfinite(phz_galaxy_probability)
                and phz_galaxy_probability >= 0.5
            )
            if (
                is_galaxy
                and np.isfinite(spurious) and spurious <= 0.5
                and np.isfinite(flux4) and flux4 > 0.0
                and np.isfinite(error4) and error4 > 0.0
                and flux4 / error4 >= 10.0
            ):
                try:
                    fluxes = np.asarray([
                        float(row.get(
                            f"flux_vis_{multiple}fwhm_aper_uJy", "nan",
                        ))
                        for multiple in range(1, 5)
                    ])
                except ValueError:
                    fluxes = np.full(4, np.nan)
                if np.all(np.isfinite(fluxes)) and np.all(fluxes > 0.0):
                    magnitudes = np.asarray(uJy_to_ab_mag(fluxes))
                    growth = -2.5 * np.log10(fluxes[:3] / fluxes[3])
                    mag_bin = int(np.searchsorted(
                        APERTURE_SCATTER_MAG_EDGES,
                        magnitudes[3],
                        side="right",
                    ) - 1)
                    if 0 <= mag_bin < len(aperture_scatter_heaps):
                        object_id = str(row.get("object_id", ""))
                        priority = int.from_bytes(hashlib.blake2b(
                            object_id.encode("utf-8"),
                            digest_size=8,
                            person=b"aper-gro",
                        ).digest())
                        sample = tuple(np.concatenate(
                            (magnitudes, growth),
                        ).tolist())
                        item = (-priority, object_id, sample)
                        heap = aperture_scatter_heaps[mag_bin]
                        if len(heap) < APERTURE_SCATTER_PER_MAG_BIN:
                            heapq.heappush(heap, item)
                        elif priority < -heap[0][0]:
                            heapq.heapreplace(heap, item)
            size_ratio = circularized / fwhm if fwhm > 0 else np.nan
            size_bin = int(np.searchsorted(
                APERTURE_SIZE_EDGES, size_ratio, side="right",
            ) - 1)
            if (
                0 <= size_bin < len(APERTURE_SIZE_EDGES) - 1
                and np.isfinite(flux4) and flux4 > 0.0
                and np.isfinite(error4) and error4 > 0.0
                and flux4 / error4 >= 10.0
            ):
                references = {
                    "1fwhm_minus_4fwhm": row.get("flux_vis_1fwhm_aper_uJy"),
                    "2fwhm_minus_4fwhm": row.get("flux_vis_2fwhm_aper_uJy"),
                    "3fwhm_minus_4fwhm": row.get("flux_vis_3fwhm_aper_uJy"),
                    "4fwhm_minus_sersic": row.get("flux_vis_sersic_uJy"),
                }
                try:
                    vis_det = float(row.get("vis_det", "nan"))
                    quality = float(row.get("det_quality_flag", "nan"))
                except ValueError:
                    vis_det = quality = np.nan
                if vis_det == 1.0 and quality == 0.0:
                    references["4fwhm_minus_kron"] = row.get(
                        "flux_detection_total_uJy",
                    )
                for key, raw_reference in references.items():
                    try:
                        reference = float(raw_reference or "nan")
                    except ValueError:
                        continue
                    if not np.isfinite(reference) or reference <= 0.0:
                        continue
                    if key.startswith("4fwhm"):
                        delta = -2.5 * np.log10(flux4 / reference)
                    else:
                        delta = -2.5 * np.log10(reference / flux4)
                    delta = float(np.clip(
                        delta,
                        APERTURE_DELTA_MAG_EDGES[0] + 1e-9,
                        APERTURE_DELTA_MAG_EDGES[-1] - 1e-9,
                    ))
                    delta_bin = int(np.searchsorted(
                        APERTURE_DELTA_MAG_EDGES, delta, side="right",
                    ) - 1)
                    aperture_histograms[key][size_bin, delta_bin] += mer_weight
                    aperture_counts[key][size_bin] += mer_weight

            # Raw 2FWHM flux-ratio colours: the same selection the colour+SFR
            # fit uses (VIS S/N floor; negative NISP fluxes exist but only
            # positive ratios have a magnitude).
            try:
                color_flux_vis = float(row.get(
                    "flux_vis_2fwhm_aper_uJy", "nan",
                ))
                color_error_vis = float(row.get(
                    "fluxerr_vis_2fwhm_aper_uJy", "nan",
                ))
            except ValueError:
                color_flux_vis = color_error_vis = np.nan
            if (
                np.isfinite(color_flux_vis) and color_flux_vis > 0.0
                and np.isfinite(color_error_vis) and color_error_vis > 0.0
                and color_flux_vis / color_error_vis >= COLOR_VIS_SNR_FLOOR
            ):
                for key, _label, numerator, denominator, _synthetic in (
                    COLOR_PANELS
                ):
                    try:
                        numerator_flux = float(row.get(numerator, "nan"))
                        denominator_flux = float(row.get(denominator, "nan"))
                    except ValueError:
                        continue
                    if (
                        np.isfinite(numerator_flux) and numerator_flux > 0.0
                        and np.isfinite(denominator_flux)
                        and denominator_flux > 0.0
                    ):
                        color = 2.5 * np.log10(
                            numerator_flux / denominator_flux
                        )
                        color_histograms[key] += np.histogram(
                            [color], COLOR_EDGES, weights=[mer_weight],
                        )[0]
            if rows % 50000 == 0:
                progress(rows, int(meta.get("rows") or rows), "stream Euclid MER + PHZ")

    parameters["magnitude"]["series"]["euclid"] = density_curve(
        MAG_EDGES, mag, area, "MER 1 − POINT_LIKE_PROB")
    for key, (_column, label, estimator) in MER_BRIGHTNESS_SERIES.items():
        selection = (
            "SPURIOUS_PROB <= 0.5; probability weight 1 − POINT_LIKE_PROB; "
            "positive reported flux"
        )
        if key == "mer_vis_kron":
            selection += "; VIS_DET = 1 and DET_QUALITY_FLAG = 0"
        parameters["magnitude"]["photometry_series"][key] = brightness_curve(
            np.asarray(brightness_magnitudes[key]),
            area,
            label=label,
            survey="euclid",
            band="Euclid VIS",
            estimator=estimator,
            selection=selection,
            weights=np.asarray(brightness_weights[key]),
            default_on=key in {"mer_vis_1fwhm", "mer_vis_4fwhm"},
        )
    trust_boundary = _empirical_five_sigma_boundary(
        np.asarray(vis_2fwhm_five_sigma_limits),
    )
    if trust_boundary is not None:
        parameters["magnitude"]["photometry_series"]["mer_vis_2fwhm"][
            "trust_boundary"
        ] = trust_boundary
    parameters["radius"]["series"]["euclid"] = density_curve(
        LOG_RADIUS_EDGES, radius, area, "MER circularized size proxy, galaxy-weighted"
    )
    parameters["radius"]["radius_series"]["euclid_detection"] = radius_curve(
        np.asarray(radius_values["euclid_detection"]),
        area,
        label="Euclid · detection a",
        source="euclid",
        radius_type="detection",
        definition="VIS detection/deblender semi-major axis, 0.1 arcsec/pixel",
        weights=np.asarray(radius_weights["euclid_detection"]),
        default_on=False,
    )
    parameters["radius"]["radius_series"]["euclid_kron"] = radius_curve(
        np.asarray(radius_values["euclid_kron"]),
        area,
        label="Euclid · Kron radius",
        source="euclid",
        radius_type="kron",
        definition="VIS Kron radius reported by the MER photometry catalogue, 0.1 arcsec/pixel",
        weights=np.asarray(radius_weights["euclid_kron"]),
        default_on=False,
    )
    if radius_values["euclid_sersic_re"]:
        parameters["radius"]["radius_series"]["euclid_sersic_re"] = (
            radius_curve(
                np.asarray(radius_values["euclid_sersic_re"]),
                area,
                label="Euclid PHZ/MER · VIS Sérsic Rₑ",
                source="euclid",
                radius_type="half_light",
                definition=(
                    "MER morphology VIS Sérsic effective radius in arcsec; "
                    f"{active_release().sersic_flags_text()}; weighted by PHZ_GAL_PROB"
                ),
                weights=np.asarray(radius_weights["euclid_sersic_re"]),
                default_on=True,
            )
        )
    elif not has_sersic_re:
        parameters["radius"]["radius_missing"].append(
            "Euclid PHZ/MER VIS Sérsic Rₑ requires a version-7 MER + "
            "morphology cache; re-query the catalogue to add it."
        )
    else:
        parameters["radius"]["radius_missing"].append(
            "The MER morphology cache contains no clean positive VIS Sérsic "
            "Rₑ values with PHZ_GAL_PROB > 0."
        )
    for key, _label, _numerator, _denominator, _synthetic in COLOR_PANELS:
        parameters[key]["series"]["euclid"] = density_curve(
            COLOR_EDGES, color_histograms[key], area,
            (
                "raw 2FWHM flux-ratio colour; weight 1 − POINT_LIKE_PROB; "
                f"VIS S/N ≥ {COLOR_VIS_SNR_FLOOR:g}; positive flux ratios"
            ),
        )
    coverage = meta.get("phz_coverage") or {}
    return {
        "available": True,
        "rows": rows,
        "area_arcmin2": area,
        "schema_version": meta.get("catalog_version"),
        "phz_pdf_rows": int(meta.get("phz_pdf_rows") or 0),
        "phz_pdf_source": meta.get("phz_pdf_source"),
        "phz_pdf_activation_eligible": meta.get("phz_pdf_activation_eligible"),
        "phz_coverage": coverage,
        "aperture_growth": _aperture_growth_payload(
            aperture_histograms, aperture_counts,
        ),
        "aperture_scatter": _aperture_scatter_payload([
            (-negative_priority, object_id, sample)
            for heap in aperture_scatter_heaps
            for negative_priority, object_id, sample in heap
        ]),
        "detail": (
            f"MER + PHZ cache, schema v{meta.get('catalog_version')}"
        ),
    }
