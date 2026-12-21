"""The whole assessment, from saved products to the report, returns the recorded numbers.

The products are synthetic: one tile with MER cutouts in four bands, and native exposures with a known noise.
``assessment_pins.json`` holds the measured statistics. They compare up to 1e-6, because the last digits depend on
the linear-algebra library. Record them again only for an intended change of a measurement::

    python -m tests.noise_assessment.test_assessment_pins
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from euclid_polish.io.checksums import file_sha256
from euclid_polish_lab.noise_assessment import BANDS
from euclid_polish_lab.noise_assessment.archive import read_json, save_json
from euclid_polish_lab.noise_assessment.differences import measure_exposures, pair_fingerprints
from euclid_polish_lab.noise_assessment.measurement import measure_mer, mer_conversion
from euclid_polish_lab.noise_assessment.report import build_report

PINS = Path(__file__).with_name("assessment_pins.json")
RA, DEC = 52.0, -28.0


def sky_header(shape: tuple[int, int], scale: float, *, angle: float = 0.0) -> fits.Header:
    """A tangent-plane header centered on the patch."""
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [RA, DEC]
    wcs.wcs.crpix = [(shape[1] + 1) / 2, (shape[0] + 1) / 2]
    wcs.wcs.cdelt = [-scale / 3600, scale / 3600]
    turn = np.deg2rad(angle)
    wcs.wcs.pc = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    header = fits.Header([("NAXIS", 2), ("NAXIS1", shape[1]), ("NAXIS2", shape[0])])
    header.extend(wcs.to_header(), update=True)
    return header


def sources(shape: tuple[int, int], scale: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(shape)
    image = np.zeros(shape)
    for _ in range(6):
        y, x = rng.uniform(0.2, 0.8, 2) * shape
        image += rng.uniform(20, 120) * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * (0.25 / scale) ** 2))
    return image


def write_mer_products(root: Path, patch_id: str, seed: int) -> dict[str, Any]:
    shape, products = (70, 70), {}
    for index, band in enumerate(BANDS):
        rng = np.random.default_rng(100 * seed + index)
        header = sky_header(shape, 0.1)
        header.update({
            "DATASETR": "Q1_R1", "FILTER": band if band == "VIS" else "NIR_" + band,
            "MAGZERO": 24.6 if band == "VIS" else 29.8, "COMBINET": "MEDIAN", "RESAMPT1": "BILINEAR",
        })
        rms = np.full(shape, 2.0 + 0.1 * seed) + 0.01 * np.indices(shape)[1]
        science = sources(shape, 0.1, seed) + rng.normal(size=shape) * rms
        flags = np.zeros(shape, dtype=np.int32)
        flags[:2], flags[30, 30:40] = 1, 4
        products[band] = {"status": "verified"}
        for role, values in (("science", science), ("rms", rms), ("flags", flags)):
            path = root / "cache" / f"{patch_id}_{band}_{role}.fits"
            path.parent.mkdir(exist_ok=True)
            stored = values if role == "flags" else values.astype(np.float32)
            fits.PrimaryHDU(stored, header).writeto(path)
            products[band][role] = {"local_path": str(path.relative_to(root)), "sha256": file_sha256(path)}
    return products


def write_exposure(root: Path, name: str, band: str, seed: int) -> dict[str, Any]:
    scale = 0.1 if band == "VIS" else 0.3
    shape = (128, 128)
    rng = np.random.default_rng([seed, BANDS.index(band)])
    header = sky_header(shape, scale, angle=0.5 * seed)
    rms = np.full(shape, 3.0)
    flags = np.zeros(shape, dtype=np.int64)
    flags[70, 61:64] = 1
    flags[40, 40] = 2
    side = 9 if band == "VIS" else 5
    offset = np.arange(side) - side // 2
    profile = np.exp(-offset**2 / (2 * (0.9 + 0.05 * seed) ** 2))
    path = root / "exposures" / f"{name}.npz"
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        path, science=sources(shape, scale, 5 + BANDS.index(band)) + 10.0 + rng.normal(size=shape) * rms, rms=rms, flags=flags,
        background=np.full(shape, 10.0), psf=np.outer(profile, profile) / profile.sum() ** 2,
        wcs_header=np.array(header.tostring(sep="\n")),
    )
    return {
        "status": "acquired", "input_exposure_ids": [name], "arrays": str(path.relative_to(root)),
        "arrays_sha256": file_sha256(path), "psf": {"oversampling": 1.0, "spatial_model_limit": "synthetic"},
        "conversion": {"exptime_s": 100.0 + seed, "science_factor": 1.0 + 0.1 * seed},
    }


def write_assessment(root: Path) -> None:
    """Three central pointings and the stress case; native exposures for the first pointing only."""
    patches, selection, pointings = [], [], {}
    for index, (field, kind) in enumerate(
            (("EDF-N", "central"), ("EDF-S", "central"), ("EDF-F", "central"), ("EDF-F", "extreme"))):
        patch_id = f"pointing_{index:04d}"
        patches.append({
            "patch_id": patch_id, "sample_id": index, "field": field, "kind": kind, "ra": RA, "dec": DEC,
            "size": 64, "ancestry": [{"observationid": f"obs{index}"}],
            "mer": write_mer_products(root, patch_id, index + 1),
        })
        selection.append({"patch_id": patch_id, "sample_id": index, "field": field, "selection_vis_rms": 1.0 + index,
                          "stratum": "low" if kind == "central" else "bright-star stress case"})
    write_saved_example(root, patches[3])
    for selected in selection[:2]:
        count = 4 if selected["sample_id"] == 0 else 1
        bands = {}
        for band in BANDS:
            names = [f"{selected['patch_id']}_{band}_{i}" for i in range(count)]
            bands[band] = {name: write_exposure(root, name, band, i + 1) for i, name in enumerate(names)}
        pointings[selected["patch_id"]] = {"selection": selected, "bands": bands}
    pointings["pointing_0001"]["bands"]["VIS"]["lost"] = {"status": "unavailable", "reason": "No PSF"}
    save_json(root / "manifest.json", {"patches": patches, "validation_selection": selection})
    save_json(root / "exposures.json", {"pointings": pointings})


def write_saved_example(root: Path, patch: dict[str, Any]) -> None:
    """The stress case repeats a saved example, which the measurement has to reproduce."""
    science, header = fits.getdata(root / patch["mer"]["VIS"]["science"]["local_path"], header=True)
    electrons = np.asarray(science, dtype=float) * mer_conversion(header, "VIS")["science_factor"]
    reference = sky_header((64, 64), 0.1)
    path = root / "references" / "example.npz"
    path.parent.mkdir()
    np.savez_compressed(path, original_e=electrons[3:67, 3:67])
    patch.update({
        "reference_wcs_header": reference.tostring(sep="\n"), "example_array": str(path.relative_to(root)),
        "example_array_sha256": file_sha256(path), "legacy_example": {"saved_sigma_e_per_pixel": 2.5},
    })


def report_outline(html: str) -> list[str]:
    """Headings, fold titles and table headers of the report, in order."""
    html = re.sub(r"<pre>.*?</pre>", "", html, flags=re.S)
    found = re.findall(r"<(h1|h2|summary|thead)>(.*?)</\1>", html, flags=re.S)
    return [re.sub(r"<[^>]+>", "|", text) for _, text in found]


def measured(root: Path) -> dict[str, Any]:
    write_assessment(root)
    measure_mer(root)
    measure_exposures(root, draws=32, size=80)
    report = build_report(root)
    summary = read_json(root / "summary.json")
    mer_keys = ("patch_id", "band", "status", "legacy_mad", "legacy_mask_fraction", "official_rms_median",
                "official_rms_rms", "mad_to_total_rms_ratio", "valid_fraction", "flag_value_counts",
                "saved_example")
    pair_keys = ("patch_id", "band", "status", "reason", "pair_index", "statistics", "transformations")
    return {
        "mer": [{key: row.get(key) for key in mer_keys} for row in summary["mer_measurements"]],
        "pairs": [{key: row.get(key) for key in pair_keys} for row in summary["exposure_measurements"]],
        "predictions": [{key: value for key, value in row.items() if key != "arrays_sha256"}
                        for row in summary["mer_predictions"]],
        "four_band_summary": summary["four_band_summary"],
        "pointing_summary": summary["exposure_pointing_summary"],
        "pointing_diagnostics": summary["exposure_pointing_diagnostics"],
        "associations": summary["mer_descriptive_associations"],
        "stress": summary["stress_rms_range_diagnostics"],
        "complete": summary["assessment_complete"],
        "report": report_outline(report.read_text()),
        "figures": sorted(path.name for path in (root / "figures").iterdir()),
    }


def assert_same(found: Any, pinned: Any, where: str) -> None:
    if isinstance(pinned, dict):
        assert sorted(found) == sorted(pinned), where
        for key, value in pinned.items():
            assert_same(found[key], value, f"{where}.{key}")
    elif isinstance(pinned, list):
        assert len(found) == len(pinned), where
        for index, value in enumerate(pinned):
            assert_same(found[index], value, f"{where}[{index}]")
    elif isinstance(pinned, float):
        assert found == pytest.approx(pinned, rel=1e-6, abs=1e-9), where
    else:
        assert found == pinned, where


@pytest.mark.slow
def test_the_assessment_returns_the_recorded_numbers(tmp_path):
    assert_same(measured(tmp_path), json.loads(PINS.read_text()),
                "an intended change of a pair needs a new differences.MEASUREMENT_VERSION; pins")

    summary = read_json(tmp_path / "summary.json")
    assert summary["exposure_processing_parameters"] == {
        "output_size": 80, "draws": 32, "measurement_version": 1, "block_size_pixels": 16}
    assert_pairs_are_kept(tmp_path, summary["exposure_measurements"])

    # The first assessments were saved under fingerprints without a version number.
    exposures = read_json(tmp_path / "exposures.json")["pointings"]["pointing_0000"]["bands"]
    for row in summary["exposure_measurements"]:
        if row["status"] == "measured":
            pair = [exposures[row["band"]][name] for name in row["input_exposure_ids"]]
            row["measurement_fingerprint"] = pair_fingerprints(pair[0], pair[1], 80)[1]
    save_json(tmp_path / "summary.json", summary)
    assert_pairs_are_kept(tmp_path, summary["exposure_measurements"])


def assert_pairs_are_kept(root: Path, pairs: list[dict[str, Any]]) -> None:
    """Measuring again returns the saved pairs and writes no array of a pair."""
    written = {path: path.stat().st_mtime_ns for path in (root / "arrays").glob("*_pair*.npz")}
    assert written
    assert measure_exposures(root, draws=32, size=80)["exposure_measurements"] == pairs
    assert {path: path.stat().st_mtime_ns for path in written} == written, "unchanged pairs are not remeasured"


def test_the_fingerprint_of_the_first_assessment_is_known():
    exposure = {"arrays_sha256": "a", "conversion": {"exptime_s": 1.0}}
    assert pair_fingerprints(exposure, exposure, 80)[1] == (
        "07635ae8a0d2aba9f8111d5239da2e599481d221e535f5b6789997c6a63aac21")


def test_a_changed_exposure_file_is_refused(tmp_path):
    write_assessment(tmp_path)
    measure_mer(tmp_path)
    exposures = read_json(tmp_path / "exposures.json")
    for exposure in exposures["pointings"]["pointing_0000"]["bands"]["VIS"].values():
        exposure["arrays_sha256"] = hashlib.sha256(b"other").hexdigest()
    save_json(tmp_path / "exposures.json", exposures)
    pairs = measure_exposures(tmp_path, draws=32, size=80)["exposure_measurements"]
    refused = [row for row in pairs if row["band"] == "VIS" and row["patch_id"] == "pointing_0000"]
    assert [row["reason"] for row in refused] == ["Exposure array checksum mismatch"] * 2


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        PINS.write_text(json.dumps(measured(Path(folder)), indent=1, sort_keys=True) + "\n")
