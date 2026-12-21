"""What the cached cones of Euclid sources measure: brightness, size, color and aperture growth."""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from euclid_polish.io.tolerant import read_json
from euclid_polish.photometry import uJy_to_ab_mag
from euclid_polish_lab.population.census.files import euclid_catalog_meta_path, euclid_catalog_path
from euclid_polish_lab.population.distributions.curves import (
    COLOR_EDGES,
    COLOR_PANELS,
    LOG_RADIUS_EDGES,
    MAG_EDGES,
    ColorPanel,
    SourceCurves,
    brightness_curve,
    density_curve,
    radius_curve,
)

#: The color+SFR fit has the same floor: below this VIS 2FWHM S/N the
#: denominator of the flux ratio is mostly noise and the color means nothing.
COLOR_VIS_SNR_FLOOR = 5.0
#: Axes of the catalog are in VIS pixels of the MER mosaics.
_MER_PIXEL_ARCSEC = 0.1
_APERTURE_SNR_FLOOR = 10.0
_APERTURE_SIZE_EDGES = np.asarray([0.0, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0])
_APERTURE_DELTA_MAG_EDGES = np.linspace(-1.0, 4.0, 251)
_APERTURE_SCATTER_MAG_EDGES = np.arange(14.0, 30.0001, 0.5)
_APERTURE_SCATTER_PER_MAG_BIN = 250

#: curve -> (flux column, label, estimator)
MER_BRIGHTNESS_SERIES = {
    "mer_vis_1fwhm": ("flux_vis_1fwhm_aper_uJy", "VIS · 1 FWHM", "1-FWHM diameter aperture"),
    "mer_vis_2fwhm": ("flux_vis_2fwhm_aper_uJy", "VIS · 2 FWHM", "2-FWHM diameter aperture"),
    "mer_vis_3fwhm": ("flux_vis_3fwhm_aper_uJy", "VIS · 3 FWHM", "3-FWHM diameter aperture"),
    "mer_vis_4fwhm": ("flux_vis_4fwhm_aper_uJy", "VIS · 4 FWHM", "4-FWHM diameter aperture"),
    "mer_vis_kron": ("flux_detection_total_uJy", "VIS detection · Kron", "Kron total aperture"),
    "mer_vis_sersic": ("flux_vis_sersic_uJy", "VIS · Sérsic", "Sérsic-model total"),
}
_VIS_APERTURE_FLUXES = tuple(f"flux_vis_{multiple}fwhm_aper_uJy" for multiple in range(1, 5))
_COLUMNS = tuple(dict.fromkeys((
    "point_like_prob", "spurious_prob", "phz_gal_prob", "mag_vis", "semimajor_axis", "ellipticity",
    "kron_radius", "fwhm", "vis_det", "det_quality_flag",
    "fluxerr_vis_2fwhm_aper_uJy", "fluxerr_vis_4fwhm_aper_uJy",
    *(column for column, _, _ in MER_BRIGHTNESS_SERIES.values()),
    *(column for panel in COLOR_PANELS for column in (panel.numerator, panel.denominator)),
)))

#: Told the rows read, the rows expected and what is being read.
Progress = Callable[[int, int, str], None]


@dataclass(frozen=True)
class _Sources:
    """Rows of the census as columns; a missing value is NaN, and ``empty`` marks the empty cells."""

    values: dict[str, np.ndarray]
    empty: dict[str, np.ndarray]
    object_id: np.ndarray
    kind: np.ndarray

    def __len__(self) -> int:
        return int(self.object_id.size)

    def __getitem__(self, column: str) -> np.ndarray:
        return self.values[column]

    def together(self, *columns: str) -> tuple[np.ndarray, ...]:
        """Values that only count together: an empty cell in one of the columns hides the others too."""
        hidden = np.any([self.empty[column] for column in columns], axis=0)
        return tuple(np.where(hidden, np.nan, self.values[column]) for column in columns)

    def select(self, rows: np.ndarray) -> _Sources:
        return _Sources(
            {column: values[rows] for column, values in self.values.items()},
            {column: empty[rows] for column, empty in self.empty.items()},
            self.object_id[rows],
            self.kind[rows],
        )

    def star_free_weight(self) -> np.ndarray:
        """Probability that each source is not a star, as the MER catalog gives it."""
        return 1.0 - self["point_like_prob"]

    def clean_detection(self) -> np.ndarray:
        """Which sources were detected in VIS itself and without a quality flag."""
        detected, quality = self.together("vis_det", "det_quality_flag")
        return (detected == 1.0) & (quality == 0.0)

    def bright_in_widest_aperture(self) -> np.ndarray:
        """Which sources have a 4 FWHM flux that is good enough to compare other fluxes with."""
        _, flux, error = self.together(
            "fwhm", "flux_vis_4fwhm_aper_uJy", "fluxerr_vis_4fwhm_aper_uJy")
        return _signal_to_noise_at_least(_APERTURE_SNR_FLOOR, flux, error)

    def circularized_radius(self) -> np.ndarray:
        """Radius in arcsec of a circle with the area of the detection ellipse."""
        semimajor, ellipticity = self.together("semimajor_axis", "ellipticity")
        return _MER_PIXEL_ARCSEC * semimajor * np.sqrt(np.fmax(0.0, 1.0 - ellipticity))


def read_census(progress: Progress) -> SourceCurves:
    """Curves of the census of Euclid sources in the cached cones."""
    path = euclid_catalog_path()
    meta = read_json(euclid_catalog_meta_path()) or {}
    area = float(meta.get("area_arcmin2") or 0.0)
    if not path.is_file() or area <= 0:
        return SourceCurves.unavailable("Query Euclid MER + PHZ to create the catalogue cache.")
    everything = _read_sources(path, int(meta.get("rows") or 0), progress)
    point, spurious = everything["point_like_prob"], everything["spurious_prob"]
    real = everything.select((point >= 0) & (point <= 1) & (spurious <= 0.5))
    measured = real.select(~real.empty["mag_vis"])
    weight = measured.star_free_weight()
    brightness = _brightness_curves(measured, weight, area)
    depth = _empirical_five_sigma_boundary(real)
    if depth is not None:
        brightness["mer_vis_2fwhm"]["trust_boundary"] = depth
    circularized = measured.circularized_radius()
    sized = np.isfinite(circularized) & (circularized > 0)
    return SourceCurves(
        summary={
            "available": True,
            "rows": len(everything),
            "area_arcmin2": area,
            "schema_version": meta.get("catalog_version"),
            "phz_pdf_rows": int(meta.get("phz_pdf_rows") or 0),
            "phz_pdf_source": meta.get("phz_pdf_source"),
            "phz_pdf_activation_eligible": meta.get("phz_pdf_activation_eligible"),
            "phz_coverage": meta.get("phz_coverage") or {},
            "aperture_growth": _aperture_growth(measured, weight),
            "aperture_scatter": _aperture_scatter(measured),
            "detail": f"MER + PHZ cache, schema v{meta.get('catalog_version')}",
        },
        densities={
            "magnitude": density_curve(
                MAG_EDGES, _weighted_histogram(measured["mag_vis"], weight, MAG_EDGES), area,
                "MER 1 − POINT_LIKE_PROB"),
            "radius": density_curve(
                LOG_RADIUS_EDGES,
                _weighted_histogram(np.log10(circularized[sized]), weight[sized], LOG_RADIUS_EDGES),
                area, "MER circularized size proxy, galaxy-weighted"),
            **{panel.key: _color_curve(measured, weight, panel, area) for panel in COLOR_PANELS},
        },
        brightness=brightness,
        radii=_radius_curves(measured, weight, area),
    )


def _read_sources(path: Path, expected_rows: int, progress: Progress) -> _Sources:
    cells: dict[str, list[float]] = {column: [] for column in _COLUMNS}
    empty: dict[str, list[bool]] = {column: [] for column in _COLUMNS}
    object_ids: list[str] = []
    kinds: list[str] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for count, row in enumerate(csv.DictReader(handle), start=1):
            object_ids.append(row.get("object_id", ""))
            kinds.append(row.get("type", ""))
            for column in _COLUMNS:
                # A column that an older cache lacks reads as unknown, not as an empty cell.
                text = row.get(column, "nan")
                empty[column].append(text == "")
                cells[column].append(float(text or "nan"))
            if count % 50000 == 0:
                progress(count, expected_rows or count, "stream Euclid MER + PHZ")
    return _Sources(
        {column: np.asarray(values, dtype=np.float64) for column, values in cells.items()},
        {column: np.asarray(values, dtype=bool) for column, values in empty.items()},
        np.asarray(object_ids, dtype=object),
        np.asarray(kinds, dtype=object),
    )


def _signal_to_noise_at_least(floor: float, flux: np.ndarray, error: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (
            np.isfinite(flux) & (flux > 0.0) & np.isfinite(error) & (error > 0.0)
            & (flux / error >= floor)
        )


def _weighted_histogram(values: np.ndarray, weight: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Sum of the weights per bin, added up source by source; the last edge belongs to the last bin."""
    inside = (values >= edges[0]) & (values <= edges[-1])
    index = np.minimum(np.searchsorted(edges, values[inside], side="right") - 1, edges.size - 2)
    return np.bincount(index, weights=weight[inside], minlength=edges.size - 1)


def _empirical_five_sigma_boundary(sources: _Sources) -> dict[str, Any] | None:
    """The depth of the survey: the spread of the 5 sigma limits that the flux errors of galaxies give."""
    error = sources["fluxerr_vis_2fwhm_aper_uJy"]
    used = (sources["phz_gal_prob"] >= 0.5) & np.isfinite(error) & (error > 0.0)
    limits = np.asarray(uJy_to_ab_mag(5.0 * error[used]))
    if limits.size == 0:
        return None
    lower, median, upper = np.percentile(limits, [16.0, 50.0, 84.0])
    return {
        "kind": "empirical_5sigma",
        "magnitude": float(median),
        "lower_magnitude": float(lower),
        "upper_magnitude": float(upper),
        "snr": 5.0,
        "sample_size": int(limits.size),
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


def _brightness_curves(sources: _Sources, weight: np.ndarray, area: float) -> dict[str, dict[str, Any]]:
    """Number counts for every flux that the MER catalog reports in VIS."""
    curves = {}
    for key, (column, label, estimator) in MER_BRIGHTNESS_SERIES.items():
        flux = sources[column]
        used = np.isfinite(flux) & (flux > 0.0)
        selection = (
            "SPURIOUS_PROB <= 0.5; probability weight 1 − POINT_LIKE_PROB; "
            "positive reported flux"
        )
        if key == "mer_vis_kron":
            used &= sources.clean_detection()
            selection += "; VIS_DET = 1 and DET_QUALITY_FLAG = 0"
        curves[key] = brightness_curve(
            np.asarray(uJy_to_ab_mag(flux[used])),
            area,
            label=label,
            survey="euclid",
            band="Euclid VIS",
            estimator=estimator,
            selection=selection,
            weights=weight[used],
            default_on=key in {"mer_vis_1fwhm", "mer_vis_4fwhm"},
        )
    return curves


def _radius_curves(sources: _Sources, weight: np.ndarray, area: float) -> dict[str, dict[str, Any]]:
    semimajor, _ = sources.together("semimajor_axis", "ellipticity")
    return {
        "euclid_detection": radius_curve(
            _MER_PIXEL_ARCSEC * semimajor,
            area,
            label="Euclid · detection a",
            source="euclid",
            radius_type="detection",
            definition="VIS detection/deblender semi-major axis, 0.1 arcsec/pixel",
            weights=weight,
        ),
        "euclid_kron": radius_curve(
            _MER_PIXEL_ARCSEC * sources["kron_radius"],
            area,
            label="Euclid · Kron radius",
            source="euclid",
            radius_type="kron",
            definition="VIS Kron radius reported by the MER photometry catalogue, 0.1 arcsec/pixel",
            weights=weight,
        ),
    }


def _color_curve(
    sources: _Sources, weight: np.ndarray, panel: ColorPanel, area: float,
) -> dict[str, Any]:
    """Raw 2FWHM flux-ratio colors with the selection of the color+SFR fit.

    NISP fluxes can be negative; only positive ratios have a color.
    """
    flux_vis, error_vis = sources.together("flux_vis_2fwhm_aper_uJy", "fluxerr_vis_2fwhm_aper_uJy")
    numerator, denominator = sources.together(panel.numerator, panel.denominator)
    used = (
        _signal_to_noise_at_least(COLOR_VIS_SNR_FLOOR, flux_vis, error_vis)
        & np.isfinite(numerator) & (numerator > 0.0)
        & np.isfinite(denominator) & (denominator > 0.0)
    )
    color = 2.5 * np.log10(numerator[used] / denominator[used])
    return density_curve(
        COLOR_EDGES, _weighted_histogram(color, weight[used], COLOR_EDGES), area,
        "raw 2FWHM flux-ratio colour; weight 1 − POINT_LIKE_PROB; "
        f"VIS S/N ≥ {COLOR_VIS_SNR_FLOOR:g}; positive flux ratios",
    )


def _aperture_growth(sources: _Sources, weight: np.ndarray) -> dict[str, Any]:
    """How much light the apertures miss, against the size of the source over the PSF."""
    fwhm, flux4, _ = sources.together("fwhm", "flux_vis_4fwhm_aper_uJy", "fluxerr_vis_4fwhm_aper_uJy")
    with np.errstate(divide="ignore", invalid="ignore"):
        size = np.where(fwhm > 0, sources.circularized_radius() / fwhm, np.nan)
    size_bins = _APERTURE_SIZE_EDGES.size - 1
    size_bin = np.searchsorted(_APERTURE_SIZE_EDGES, size, side="right") - 1
    usable = (size_bin >= 0) & (size_bin < size_bins) & sources.bright_in_widest_aperture()
    total_fluxes = {
        "4fwhm_minus_kron": np.where(
            sources.clean_detection(), sources["flux_detection_total_uJy"], np.nan),
        "4fwhm_minus_sersic": sources["flux_vis_sersic_uJy"],
    }
    comparisons = {
        **{f"{multiple}fwhm_minus_4fwhm": (sources[column], flux4)
           for multiple, column in enumerate(_VIS_APERTURE_FLUXES[:3], start=1)},
        **{key: (flux4, total) for key, total in total_fluxes.items()},
    }
    curves = {}
    for key, (smaller, larger) in comparisons.items():
        other = larger if key in total_fluxes else smaller
        used = usable & np.isfinite(other) & (other > 0.0)
        curves[key] = _growth_curve(
            size_bin[used], -2.5 * np.log10(smaller[used] / larger[used]), weight[used])
    return {
        "x": (0.5 * (_APERTURE_SIZE_EDGES[:-1] + _APERTURE_SIZE_EDGES[1:])).tolist(),
        "x_edges": _APERTURE_SIZE_EDGES.tolist(),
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


def _growth_curve(size_bin: np.ndarray, delta: np.ndarray, weight: np.ndarray) -> dict[str, Any]:
    """Weighted quantiles of the magnitude differences in every bin of size."""
    edges = _APERTURE_DELTA_MAG_EDGES
    size_bins, delta_bins = _APERTURE_SIZE_EDGES.size - 1, edges.size - 1
    delta_bin = np.searchsorted(
        edges, np.clip(delta, edges[0] + 1e-9, edges[-1] - 1e-9), side="right") - 1
    histogram = np.bincount(
        size_bin * delta_bins + delta_bin, weights=weight, minlength=size_bins * delta_bins,
    ).reshape(size_bins, delta_bins)
    return {
        "p16": _row_quantiles(histogram, edges, 0.16),
        "median": _row_quantiles(histogram, edges, 0.50),
        "p84": _row_quantiles(histogram, edges, 0.84),
        "weighted_count": np.bincount(size_bin, weights=weight, minlength=size_bins).tolist(),
    }


def _row_quantiles(histogram: np.ndarray, edges: np.ndarray, probability: float) -> list[float | None]:
    """Approximate quantile of every row of a histogram, ``None`` for an empty row."""
    centers = 0.5 * (edges[:-1] + edges[1:])
    quantiles: list[float | None] = []
    for row in histogram:
        total = float(np.sum(row))
        quantiles.append(
            float(np.interp(probability * total, np.cumsum(row), centers)) if total > 0.0 else None)
    return quantiles


def _aperture_scatter(sources: _Sources) -> dict[str, Any]:
    """Aperture magnitudes of single galaxies, at most a fixed number per bin of magnitude.

    A hash of the object id decides who is shown, so a rebuilt page shows the same galaxies.
    """
    galaxy = (sources.kind == "galaxy") | (
        (sources.kind == "unknown") & (sources["phz_gal_prob"] >= 0.5))
    fluxes = np.stack(sources.together(*_VIS_APERTURE_FLUXES), axis=1)
    used = galaxy & sources.bright_in_widest_aperture() & np.all(
        np.isfinite(fluxes) & (fluxes > 0.0), axis=1)
    fluxes, object_ids = fluxes[used], sources.object_id[used]
    magnitudes = np.asarray(uJy_to_ab_mag(fluxes))
    growth = -2.5 * np.log10(fluxes[:, :3] / fluxes[:, 3:])
    mag_bin = np.searchsorted(_APERTURE_SCATTER_MAG_EDGES, magnitudes[:, 3], side="right") - 1
    priorities = [_display_priority(object_id) for object_id in object_ids]
    shown: list[int] = []
    for index in range(_APERTURE_SCATTER_MAG_EDGES.size - 1):
        candidates = np.flatnonzero(mag_bin == index).tolist()
        shown.extend(sorted(candidates, key=priorities.__getitem__)[:_APERTURE_SCATTER_PER_MAG_BIN])
    shown.sort(key=lambda row: (magnitudes[row, 3], priorities[row], object_ids[row]))
    return {
        "count": len(shown),
        "magnitudes": {f"f{index + 1}": magnitudes[shown, index].tolist() for index in range(4)},
        "growth": {f"g{index + 1}": growth[shown, index].tolist() for index in range(3)},
        "definitions": {
            "g1": "m1 - m4 = -2.5 log10(F1 / F4)",
            "g2": "m2 - m4 = -2.5 log10(F2 / F4)",
            "g3": "m3 - m4 = -2.5 log10(F3 / F4)",
        },
        "selection": (
            "MER EXTENDED_FLAG galaxies plus otherwise unclassified sources "
            "with PHZ_GAL_PROB >= 0.5; SPURIOUS_PROB <= 0.5, positive VIS "
            "F1-F4 fluxes, and VIS F4 S/N >= 10; deterministic sample "
            f"capped at {_APERTURE_SCATTER_PER_MAG_BIN} objects per 0.5-mag "
            "F4 bin"
        ),
    }


def _display_priority(object_id: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(object_id.encode("utf-8"), digest_size=8, person=b"aper-gro").digest())
