"""Brightness, size and color of the galaxies in the synthetic fields."""

from __future__ import annotations

import csv
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from euclid_polish.config import Config
from euclid_polish.image.tfio import deserialize_image
from euclid_polish.io.tolerant import finite
from euclid_polish.photometry import electrons_to_ab_mag
from euclid_polish.sky.generation.source_catalog import source_is_off_field
from euclid_polish_lab.population.distributions.curves import (
    COLOR_EDGES,
    COLOR_PANELS,
    SourceCurves,
    brightness_curve,
    density_curve,
    radius_curve,
)
from euclid_polish_lab.population.distributions.half_light import measure_half_light_radii
from euclid_polish_lab.population.distributions.magnitude_radius import GalaxySample
from euclid_polish_lab.population.fields.geometry import FIELD_AREA_ARCMIN2

_SPLIT_ORDER = ("train", "test", "validate")
#: (band, flux column, magnitude column, label)
_TOTAL_MAGNITUDES = (
    ("VIS", "flux_vis_e", "mag_vis", "VIS total stamp"),
    ("Y_E", "flux_y_e", "mag_y_e", "Y total stamp"),
    ("J_E", "flux_j_e", "mag_j_e", "J total stamp"),
    ("H_E", "flux_h_e", "mag_h_e", "H total stamp"),
)

#: Told the fields measured so far and the fields in all.
Progress = Callable[[int, int], None]


@dataclass(frozen=True)
class GeneratedGalaxies:
    """The curves of the synthetic fields, and their galaxies for the map of magnitude and size."""

    curves: SourceCurves
    sample: GalaxySample | None = None


@dataclass(frozen=True)
class _Split:
    """The sources of one set of records, by field and in the order of the catalog."""

    name: str
    catalog: Path
    fields: dict[int, list[dict[str, Any]]]

    @classmethod
    def read(cls, catalog: Path) -> _Split:
        """Read a source catalog without the sources that lie outside their field."""
        fields: dict[int, list[dict[str, Any]]] = {}
        with catalog.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                sources = fields.setdefault(int(row["field_index"]), [])
                if not source_is_off_field(row):
                    sources.append(row)
        return cls(catalog.stem.removeprefix("sources_"), catalog, fields)


@dataclass(frozen=True)
class _Galaxies:
    """The galaxies of all splits; an unknown value is NaN.

    An older split can lack a quantity. The fields of such a split do not count for its density.
    """

    quantities: dict[str, np.ndarray]
    split: np.ndarray
    field_counts: dict[str, int]

    @property
    def count(self) -> int:
        return int(self.split.size)

    @property
    def area_arcmin2(self) -> float:
        return sum(self.field_counts.values()) * FIELD_AREA_ARCMIN2

    def splits_with(self, known: np.ndarray) -> list[str]:
        """The splits with at least one galaxy among ``known``."""
        return _ordered(set(self.split[known].tolist()))

    def area_of(self, splits: list[str]) -> float:
        return sum(self.field_counts[name] for name in splits) * FIELD_AREA_ARCMIN2

    def area_with(self, quantity: str) -> float:
        """Area to divide the counts of a quantity by."""
        known = np.isfinite(self.quantities[quantity])
        return self.area_of(self.splits_with(known)) or self.area_arcmin2

    def coverage(self) -> dict[str, dict[str, Any]]:
        """The splits and the area behind every quantity."""
        splits = {key: self.splits_with(np.isfinite(values)) for key, values in self.quantities.items()}
        return {
            key: {"splits": names, "area_arcmin2": self.area_of(names)} for key, names in splits.items()
        }


def read_generated(
    catalogs: list[Path],
    progress: Progress | None = None,
    *,
    measure_clean_images: bool = True,
) -> GeneratedGalaxies:
    """Curves of the galaxies in the given source catalogs.

    Image records of the training split are never read, even when they are there: its galaxies come from
    its catalog alone.

    Parameters
    ----------
    catalogs : list of path
        The catalogs, named ``sources_<split>.csv``.
    progress : callable, optional
        Told the fields measured so far and the number of fields.
    measure_clean_images : bool
        Measure half-light radii on the clean images beside the catalogs.
    """
    if not catalogs:
        return _unavailable("No generated source catalogues are cached.")
    splits = [_Split.read(path) for path in catalogs]
    half_light = _measure_clean_images(splits, progress) if measure_clean_images else None
    galaxies = _collect_galaxies(splits, half_light)
    if not galaxies.count:
        return _unavailable("Generated source catalogues contain no galaxies.")
    with_training = galaxies.field_counts.get("train", 0) > 0
    sample = _magnitude_radius_sample(galaxies, with_training)
    return GeneratedGalaxies(
        SourceCurves(
            summary={
                **_summary(galaxies, with_training),
                "_joint_area_arcmin2": sample.area_arcmin2,
                "_joint_label": sample.label,
                "_joint_detail": sample.detail,
            },
            densities=_color_curves(galaxies, with_training),
            brightness=_brightness_curves(galaxies),
            radii=_radius_curves(galaxies),
        ),
        sample,
    )


def _unavailable(detail: str) -> GeneratedGalaxies:
    return GeneratedGalaxies(SourceCurves.unavailable(detail))


def _ordered(splits: set[str]) -> list[str]:
    return [name for name in _SPLIT_ORDER if name in splits] + sorted(splits.difference(_SPLIT_ORDER))


def _measure_clean_images(
    splits: list[_Split], progress: Progress | None,
) -> dict[tuple[str, int, int], float]:
    """Half-light radii by split, field and place in the field."""
    total = sum(len(split.fields) for split in splits)
    radii = {}
    measured = 0
    for split in splits:
        records = split.catalog.with_name(f"clean_{split.name}.tfrecord")
        if split.name == "train" or not records.is_file():
            continue
        for field_index, record in enumerate(tf.data.TFRecordDataset([str(records)])):
            image = deserialize_image(record)
            found = measure_half_light_radii(
                np.asarray(image.data)[..., 0],
                split.fields.get(field_index, []),
                pixel_scale_arcsec=float(image.pixel_scale_arcsec),
            )
            radii.update({(split.name, field_index, place): radius for place, radius in found.items()})
            measured += 1
            if progress:
                progress(measured, total)
    return radii


def _collect_galaxies(
    splits: list[_Split], half_light: dict[tuple[str, int, int], float] | None,
) -> _Galaxies:
    """``half_light`` is ``None`` when the images were not measured."""
    rows, names, radii = [], [], []
    for split in splits:
        for field_index, sources in split.fields.items():
            for place, row in enumerate(sources):
                if str(row.get("type", "")).lower() == "galaxy":
                    rows.append(row)
                    names.append(split.name)
                    radii.append((half_light or {}).get((split.name, field_index, place), math.nan))
    quantities = _catalog_quantities(rows)
    if half_light is not None:
        quantities["clean_half_light"] = np.asarray(radii, dtype=np.float64)
    return _Galaxies(
        quantities, np.asarray(names, dtype=object), {split.name: len(split.fields) for split in splits})


def _catalog_quantities(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """The brightness, colors and size that the catalog rows give."""

    def column(*names: str) -> np.ndarray:
        # The first of the columns that holds a number.
        return np.asarray([
            next((value for name in names if (value := finite(row.get(name))) is not None), math.nan)
            for row in rows
        ], dtype=np.float64)

    quantities = {panel.key: column(panel.synthetic_column) for panel in COLOR_PANELS}
    # Catalogs written before the empirical color model have no drawn colors.
    quantities = {key: color for key, color in quantities.items() if np.any(np.isfinite(color))}
    quantities["vis_2fwhm"] = column("achieved_vis_2fwhm_mag", "target_vis_2fwhm_mag")
    for band, flux_column, magnitude_column, _ in _TOTAL_MAGNITUDES:
        flux = column(flux_column)
        quantities[_total_key(band)] = np.where(
            flux > 0.0, electrons_to_ab_mag(flux, Config.get_band(band)), column(magnitude_column))
    radius = column("re_arcsec", "target_re_arcsec")
    quantities["requested_re"] = np.where(radius > 0.0, radius, np.nan)
    return quantities


def _total_key(band: str) -> str:
    return f"{band.lower()}_total"


def _color_curves(galaxies: _Galaxies, with_training: bool) -> dict[str, dict[str, Any]]:
    scope = "training/test/validation" if with_training else "test/validation"
    return {
        panel.key: density_curve(
            COLOR_EDGES, np.histogram(color[np.isfinite(color)], COLOR_EDGES)[0],
            galaxies.area_with(panel.key), f"deconvolved {scope} colour draws from source records")
        for panel in COLOR_PANELS if (color := galaxies.quantities.get(panel.key)) is not None
    }


def _brightness_curves(galaxies: _Galaxies) -> dict[str, dict[str, Any]]:
    curves = {"synthetic_vis_2fwhm": brightness_curve(
        galaxies.quantities["vis_2fwhm"],
        galaxies.area_with("vis_2fwhm"),
        label="Generated fields · VIS 2FWHM",
        survey="synthetic",
        band="Euclid VIS",
        estimator="achieved 2FWHM-diameter aperture magnitude from source record",
        selection=(
            "galaxies in source catalogues that store an exact VIS 2FWHM "
            "magnitude; legacy training rows are excluded when unavailable"
        ),
        default_on=True,
    )}
    for band, _, _, label in _TOTAL_MAGNITUDES:
        key = _total_key(band)
        curves[f"synthetic_{key}"] = brightness_curve(
            galaxies.quantities[key],
            galaxies.area_with(key),
            label=f"Generated fields · {label}",
            survey="synthetic",
            band=f"Euclid {band.replace('_E', '')}",
            estimator="total rendered-stamp flux or its stored AB magnitude in the source catalogue",
            selection="all galaxies in the selected source-catalogue splits with this band available",
            default_on=band == "VIS",
        )
    return curves


def _radius_curves(galaxies: _Galaxies) -> dict[str, dict[str, Any]]:
    curves = {"synthetic_requested_re": radius_curve(
        galaxies.quantities["requested_re"],
        galaxies.area_with("requested_re"),
        label="Generated fields · requested Sérsic Rₑ",
        source="synthetic",
        radius_type="half_light",
        definition=(
            "actual nominal circularized Sérsic Rₑ draws stored in the source CSV; "
            "continuous-space generator geometry, not an image measurement"
        ),
        default_on=True,
    )}
    if "clean_half_light" in galaxies.quantities:
        curves["synthetic_clean_half_light"] = radius_curve(
            galaxies.quantities["clean_half_light"],
            galaxies.area_with("clean_half_light"),
            label="Generated fields · clean-image half-light radius",
            source="synthetic",
            radius_type="rendered_half_light",
            definition=(
                "circular curve-of-growth half-light radius measured directly "
                "on starless clean VIS images; catalogue total flux sets the "
                "endpoint; neighbour-contamination bound <= 10%; resolution "
                "floor is one 0.05 arcsec clean-image pixel"
            ),
            default_on=True,
        )
    return curves


def _magnitude_radius_sample(galaxies: _Galaxies, with_training: bool) -> GalaxySample:
    """The galaxies with both an aperture magnitude and a requested radius."""
    magnitude, radius = galaxies.quantities["vis_2fwhm"], galaxies.quantities["requested_re"]
    splits = galaxies.splits_with(np.isfinite(magnitude) & np.isfinite(radius))
    if with_training and "train" not in splits:
        label = "Current generated galaxies · exact 2FWHM subset"
        detail = (
            "Exact test + validation VIS 2FWHM source-record magnitude × "
            "requested circularized Sérsic Rₑ draws. The legacy training "
            "catalogue has no 2FWHM magnitude, so it is not substituted with "
            "total VIS in this estimator-matched contour."
        )
    elif with_training:
        label = "Generated galaxies · all catalogued splits"
        detail = (
            "Training + test + validation VIS 2FWHM source-record magnitude × "
            "requested circularized Sérsic Rₑ draws"
        )
    else:
        label = "Current generated galaxies"
        detail = (
            "Actual test + validation VIS 2FWHM source-record magnitude × "
            "requested circularized Sérsic Rₑ draws"
        )
    return GalaxySample(magnitude, radius, galaxies.area_of(splits), label, detail)


def _summary(galaxies: _Galaxies, with_training: bool) -> dict[str, Any]:
    measured = int(np.count_nonzero(np.isfinite(galaxies.quantities.get("clean_half_light", []))))
    fields = sum(galaxies.field_counts.values())
    if with_training:
        detail = (
            f"Training + test + validation source catalogues ({fields:,} "
            "fields); training is catalogue-only and no training image "
            "records are local or read"
        )
    else:
        detail = (
            "Current regenerated test + validation draws; "
            f"{measured:,} isolated galaxy radii measured directly "
            "on clean VIS images"
        )
    return {
        "available": True,
        "rows": galaxies.count,
        "fields": fields,
        "area_arcmin2": galaxies.area_arcmin2,
        "splits": _ordered(set(galaxies.field_counts)),
        "training_included": with_training,
        "training_catalog_only": with_training,
        "training_fields": galaxies.field_counts.get("train", 0),
        "parameter_coverage": galaxies.coverage(),
        "measured_radius_rows": measured,
        "measured_radius_fraction": measured / galaxies.count,
        "detail": detail,
    }
