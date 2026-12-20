"""The empirical PHZ population: what it is for a catalog with every kind of row, and what it refuses."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from euclid_polish.photometry import ab_mag_to_uJy
from euclid_polish.sky.generation.phz_galaxy_prior import build_phz_galaxy_population_payload

ROWS = 300
Z_EDGES = np.asarray([0.1, 0.4, 0.9, 1.7, 3.0])
UNUSABLE_VALUES = {
    "point_like_prob": ("nan", "1.5", "1.0", "word"), "spurious_prob": ("0.6", "nan", "word"),
    "semimajor_axis": ("0", "-1", ""), "ellipticity": ("1.0", "-0.1"),
    "flux_detection_total_uJy": ("0", "-3", "inf"),
}


def _write_cache(directory: Path, *, columns: tuple[str, ...] = (), meta: str | None = None,
                 **arrays: np.ndarray) -> tuple[Path, Path, Path]:
    """A cache of ``ROWS`` objects. Every fifth has one unusable value, and the last ten no PDF."""
    rng = np.random.default_rng(3)
    unusable = [(name, value) for name, values in UNUSABLE_VALUES.items() for value in values]
    rows = []
    for index in range(ROWS):
        row = {
            "object_id": f"object-{index}", "point_like_prob": f"{rng.uniform(0.0, 0.9):.4f}",
            "spurious_prob": "" if index % 7 == 0 else f"{rng.uniform(0.0, 0.5):.4f}",
            "semimajor_axis": f"{10.0 ** rng.uniform(0.0, 1.3):.4f}",
            "ellipticity": f"{rng.uniform(0.0, 0.8):.4f}",
            "flux_detection_total_uJy": f"{float(ab_mag_to_uJy(rng.uniform(18.0, 26.0))):.6f}",
        }
        if index % 5 == 0:
            name, value = unusable[(index // 5) % len(unusable)]
            row[name] = value
        rows.append(row)
    catalog = directory / "catalog.csv"
    names = columns or tuple(rows[0])
    with catalog.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    weight = rng.integers(1, 64, size=(ROWS - 10, Z_EDGES.size - 1)).astype(np.float64)
    data = {"object_id": np.asarray([row["object_id"] for row in rows[:-10]]),
            "probability": weight / weight.sum(axis=1, keepdims=True), "z_edges": Z_EDGES, **arrays}
    pdf = directory / "pdf.npz"
    np.savez(pdf, **data)
    meta_path = directory / "meta.json"
    meta_path.write_text(json.dumps({"catalog_version": 6, "area_arcmin2": 7.5}) if meta is None else meta)
    return catalog, pdf, meta_path


def test_the_population_of_a_catalog_is_pinned(tmp_path):
    payload = build_phz_galaxy_population_payload(*_write_cache(tmp_path))

    assert payload["source"] == {
        "catalog_version": 6, "area_arcmin2": 7.5, "catalog_rows": 300, "selected_rows": 232,
        "selected_galaxy_weight": pytest.approx(131.8851, rel=1e-12),
    }
    assert payload["grid"]["shape"] == [4, 40, 41]
    assert payload["grid"]["density_sha256"] == (
        "be1de83b4c2e50faab40ed0922ca42aabaab0d5e119053d3f5b38ecfb9b0a983")
    assert payload["fingerprint"] == "130b48829711539c35e9535ac1f9f6e81ed15793a423741f5eb4a9c03c55c7b8"
    assert list(payload) == ["version", "kind", "valid", "active", "validated", "fingerprint", "source",
                             "selection", "measurement_model", "generation", "grid"]


def test_wider_bins_hold_the_same_density(tmp_path):
    cache = _write_cache(tmp_path)
    fine = build_phz_galaxy_population_payload(*cache)
    coarse = build_phz_galaxy_population_payload(*cache, magnitude_bin_width=0.5, log_radius_bin_width=0.1)

    assert np.prod(coarse["grid"]["shape"]) < np.prod(fine["grid"]["shape"])
    assert coarse["generation"]["surface_density_arcmin2"] == pytest.approx(
        fine["generation"]["surface_density_arcmin2"], rel=1e-6)


@pytest.mark.parametrize("meta", ["", "{}", '{"area_arcmin2": "wide"}'])
def test_the_area_must_be_there(tmp_path, meta):
    with pytest.raises(ValueError, match="metadata has no valid area"):
        build_phz_galaxy_population_payload(*_write_cache(tmp_path, meta=meta))


@pytest.mark.parametrize("area", ["0", "-2", "NaN"])
def test_the_area_must_be_positive(tmp_path, area):
    with pytest.raises(ValueError, match="area must be positive"):
        build_phz_galaxy_population_payload(*_write_cache(tmp_path, meta=f'{{"area_arcmin2": {area}}}'))


FLAT = np.full((ROWS - 10, 4), 0.25)


@pytest.mark.parametrize(("arrays", "message"), [
    ({"probability": FLAT[:, :3]}, "arrays are not aligned"),
    ({"probability": FLAT * 2.0}, "PDFs or redshift edges are invalid"),
    ({"probability": np.where(np.arange(4) == 0, np.nan, FLAT)}, "PDFs or redshift edges are invalid"),
    ({"z_edges": Z_EDGES[::-1]}, "PDFs or redshift edges are invalid"),
    ({"object_id": np.full(ROWS - 10, "object-1")}, "contains duplicate object IDs"),
])
def test_unusable_redshift_pdfs_are_refused(tmp_path, arrays, message):
    with pytest.raises(ValueError, match=message):
        build_phz_galaxy_population_payload(*_write_cache(tmp_path, **arrays))


def test_missing_redshift_pdfs_are_refused(tmp_path):
    catalog, pdf, meta = _write_cache(tmp_path)
    np.savez(pdf, object_id=np.asarray(["object-1"]))
    with pytest.raises(ValueError, match="cache is unavailable or malformed"):
        build_phz_galaxy_population_payload(catalog, pdf, meta)


def test_a_catalog_without_usable_rows_is_refused(tmp_path):
    cache = _write_cache(tmp_path, columns=("object_id", "point_like_prob"))
    with pytest.raises(ValueError, match="no usable PHZ Kron galaxy rows"):
        build_phz_galaxy_population_payload(*cache)


def test_a_huge_range_of_magnitudes_is_refused(tmp_path):
    with pytest.raises(ValueError, match="coordinate range is unreasonable"):
        build_phz_galaxy_population_payload(*_write_cache(tmp_path), magnitude_bin_width=0.001)

