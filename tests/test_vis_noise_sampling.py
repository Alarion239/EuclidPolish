"""Focused, offline tests for the independent-parent VIS sampler."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish_lab.catalog.sky_fields import (
    bundles,
    mosaics,
    parent_cutout,
    pointings,
    star_support,
    vis_samples,
)
from euclid_polish_lab.eval.real_tiles import archive_fields
from scripts import fasrc_download_euclid_sky_cutouts as script

PARENT = {
    "parent_id": "parent-1",
    "release_name": "Q1_R1",
    "product_type": "DpdMerBksMosaic",
    "mosaic_product_oid": "oid-1",
    "tile_index": "1007",
    "file_path": "/archive/q1/oid-1.fits",
}
SAMPLE = {"sample_id": 0, "parent_id": "parent-1", "parent": PARENT, "ra": 10.0, "dec": 20.0}


def _archive_row(*, oid: str = "oid-1", release: str = "Q1_R1") -> dict:
    return {
        "mosaic_product_oid": oid,
        "release_name": release,
        "product_type": "DpdMerBksMosaic",
        "fov": "POLYGON ICRS 9 19 11 19 11 21 9 21",
        "file_path": "/archive/q1",
        "file_name": f"{oid}.fits",
        "tile_index": "1007",
        "instrument_name": "VIS",
        "filter_name": "VIS",
        "technique": "IMAGE",
        "ra": 10.0,
        "dec": 20.0,
    }


def test_archive_query_freezes_release_product_and_returns_provenance():
    seen = {}

    def query_runner(query):
        seen["query"] = query
        return [_archive_row()], ""

    parents, error = mosaics.covering_mosaics(
        10.0, 20.0, 0.2, "VIS", release="Q1_R1", query_runner=query_runner,
    )

    assert error == ""
    assert len(parents) == 1
    assert "mosaic_product_oid, release_name, product_type, fov" in seen["query"]
    assert "product_type = 'DpdMerBksMosaic'" in seen["query"]
    assert "release_name = 'Q1_R1'" in seen["query"]
    assert "INTERSECTS(mosaic_product.fov, CIRCLE('ICRS'" in seen["query"]
    assert parents[0]["mosaic_product_oid"] == "oid-1"
    assert parents[0]["release_name"] == "Q1_R1"
    assert parents[0]["product_type"] == "DpdMerBksMosaic"
    assert parents[0]["coverage_clearance_deg"] > 0.9


def test_archive_accepts_bare_coordinate_tuple_returned_for_q1_fov():
    row = _archive_row()
    row["fov"] = (
        "(269.5553362130892, 63.73202611726145, "
        "268.3126611912968, 63.7320258471468, "
        "268.3006896425142, 64.26529558745882, "
        "269.5673065529143, 64.26529586403014)"
    )

    parents, error = mosaics.covering_mosaics(
        268.47762656610746,
        64.20812990727075,
        0.05028314888437672,
        "VIS",
        release="Q1_R1",
        query_runner=lambda _query: ([row], ""),
    )

    assert error == ""
    assert len(parents) == 1
    assert parents[0]["fov"] == row["fov"]
    assert np.isclose(parents[0]["coverage_clearance_deg"], 0.057822348645687895)


def test_archive_prefilter_hit_is_rejected_when_circle_crosses_fov_edge():
    parents, error = mosaics.covering_mosaics(
        10.9,
        20.0,
        0.2,
        "VIS",
        release="Q1_R1",
        query_runner=lambda _query: ([_archive_row()], ""),
    )

    assert parents == []
    assert "did not fully contain" in error


def test_parent_identity_includes_product_oid_and_release():
    first, _ = mosaics.covering_mosaics(
        10.0,
        20.0,
        0.2,
        "VIS",
        release="Q1_R1",
        query_runner=lambda _query: ([_archive_row(oid="oid-1")], ""),
    )
    second, _ = mosaics.covering_mosaics(
        10.0,
        20.0,
        0.2,
        "VIS",
        release="Q1_R1",
        query_runner=lambda _query: ([_archive_row(oid="oid-2")], ""),
    )

    assert first[0]["parent_id"] != second[0]["parent_id"]


def test_unique_parent_assignment_uses_alternate_candidate():
    candidates = pd.DataFrame.from_records([
        {"anchor_id": "a", "field": "EDF-N", "slot": 0, "candidate_rank": 0,
         "ra": 10.0, "dec": 20.0},
        {"anchor_id": "b", "field": "EDF-S", "slot": 0, "candidate_rank": 0,
         "ra": 20.0, "dec": -20.0},
        {"anchor_id": "b", "field": "EDF-S", "slot": 0, "candidate_rank": 1,
         "ra": 21.0, "dec": -20.0},
    ])

    def resolve(ra, _dec, _radius):
        parent_id = "parent-2" if ra == 21.0 else "parent-1"
        return [{"parent_id": parent_id, "tile_index": parent_id}], ""

    selected, rejections = pointings.assign_unique_parents(
        candidates,
        cutout_radius_deg=0.05,
        minimum_sample_separation_arcmin=0.0,
        parent_resolver=resolve,
    )

    assert [row["parent_id"] for row in selected] == ["parent-1", "parent-2"]
    assert selected[1]["candidate_rank"] == 1
    assert rejections["parent mosaic already selected"] == 1


def test_equal_area_support_discards_star_density_as_a_weight():
    dense = pd.DataFrame({
        "ra": np.r_[10.0 + np.arange(50) * 1e-5, 20.0],
        "dec": np.r_[np.full(50, 20.0), 20.0],
        "field": ["EDF-N"] * 51,
    })

    support = star_support.equal_area_cells(dense, cell_area_deg2=0.04)

    assert len(support) == 2
    assert sorted(support["star_count"].tolist()) == [1, 50]
    # K-means consumes these two rows, so the 50-star cell and one-star cell
    # each provide exactly one coverage-support vote.


def test_q1_deep_field_coordinate_labels_are_not_swapped():
    stars = pd.DataFrame({
        "ra": [61.241, 52.932, 269.733],
        "dec": [-48.423, -28.088, 66.018],
    })

    labelled = star_support.assign_q1_fields(stars)

    # EDF-S is at Dec −48°, EDF-F (Fornax, beside the CDF-S) at Dec −28°.
    assert labelled["field"].tolist() == ["EDF-S", "EDF-F", "EDF-N"]


def test_cluster_tie_break_follows_the_physical_field_not_the_label():
    """Equal cell counts tie on the fractional quota: EDF-F wins, then EDF-N."""
    counts = {"EDF-N": 3, "EDF-S": 3, "EDF-F": 3}
    allocation = star_support.allocate_clusters(counts, 4)
    assert allocation == {"EDF-N": 1, "EDF-S": 1, "EDF-F": 2}
    allocation = star_support.allocate_clusters({"EDF-N": 3, "EDF-S": 3}, 3)
    assert allocation == {"EDF-N": 2, "EDF-S": 1}


def test_each_mode_has_its_own_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(Config, "EUCLID_SKY_DIR", str(tmp_path / "euclid_sky"))

    samples = str(tmp_path / "euclid_sky" / "vis_noise_samples")
    assert script.default_output_dir("star-support") == samples
    assert script.default_source_manifest() == samples + "/vis_noise_sampling_manifest.json"
    assert script.default_output_dir("single-disk") == str(tmp_path / "euclid_sky")


def test_readers_of_the_manifest_look_where_the_script_writes_it():
    assert Path(script.default_source_manifest()) == archive_fields.source_manifest_path()


def test_worker_default_is_serial_only_for_large_cutouts():
    assert script.worker_count("star-support", None) == 1
    assert script.worker_count("archive-fields", None) == 1
    assert script.worker_count("single-disk", None) == 8
    assert script.worker_count("star-support", 3) == 3
    assert script.worker_count("star-support", 0) == 1


@pytest.mark.parametrize("shape, status", [
    ((2580, 2584), "written"), ((2580, 2587), "failed"), ((2550, 2560), "written"), ((2549, 2560), "failed"),
])
def test_a_field_may_be_one_percent_larger_but_not_lack_sky(tmp_path, monkeypatch, shape, status):
    def fake_download(_ra, _dec, _config, _radius, output_file, _parent):
        fits.PrimaryHDU(np.zeros(shape, dtype=np.uint8)).writeto(output_file)
        return True

    monkeypatch.setattr(parent_cutout, "download_one_cutout", fake_download)
    result = vis_samples.download_sample(SAMPLE, vis_pixels=2560, output_dir=str(tmp_path))

    assert result.status == status
    assert (result.shape == list(shape)) is (status == "written")


def test_planned_vis_download_retries_and_removes_partial_files(
    tmp_path, monkeypatch,
):
    attempts = []
    sleeps = []

    def fake_download(
        _ra, _dec, _config, _radius, output_file, _parent,
    ):
        attempts.append(Path(output_file).read_bytes() if Path(output_file).exists() else None)
        Path(output_file).write_bytes(b"partial")
        if len(attempts) < 3:
            return False
        fits.PrimaryHDU(np.ones((8, 8), dtype=np.float32)).writeto(
            output_file, overwrite=True,
        )
        return True

    monkeypatch.setattr(parent_cutout, "download_one_cutout", fake_download)
    monkeypatch.setattr(parent_cutout.time, "sleep", sleeps.append)
    result = vis_samples.download_sample(SAMPLE, vis_pixels=8, output_dir=str(tmp_path))

    assert result == vis_samples.SampleResult("written", shape=[8, 8])
    assert attempts == [None, None, None]
    assert sleeps == [2.0, 5.0]
    with fits.open(bundles.bundle_path(str(tmp_path), 0)) as hdul:
        assert hdul["VIS"].shape == (8, 8)


def test_planned_vis_download_normalizes_raw_non_string_extname(
    tmp_path, monkeypatch,
):
    def fake_download(
        _ra, _dec, _config, _radius, output_file, _parent,
    ):
        raw = fits.PrimaryHDU(np.ones((8, 8), dtype=np.float32))
        raw.header["EXTNAME"] = 7
        raw.writeto(output_file, output_verify="ignore")
        return True

    monkeypatch.setattr(parent_cutout, "download_one_cutout", fake_download)
    result = vis_samples.download_sample(SAMPLE, vis_pixels=8, output_dir=str(tmp_path))

    assert result.status == "written"
    target = bundles.bundle_path(str(tmp_path), 0)
    with fits.open(target) as hdul:
        hdul.verify("exception")
        assert hdul["VIS"].header["EXTNAME"] == "VIS"
        assert hdul["VIS"].shape == (8, 8)


def test_plan_fingerprint_freezes_stars_and_every_selection_input(tmp_path):
    stars = tmp_path / "stars.csv"
    stars.write_text("ra,dec\n10,20\n")
    plan = vis_samples.SamplingPlan(
        star_support_csv=str(stars),
        source_release="Q1_R1",
        seed=42,
        n_clusters=44,
        samples_per_cluster=1,
        support_cell_area_deg2=0.04,
        jitter_radius_deg=0.15,
        avoid_star_arcsec=30.0,
        minimum_sample_separation_arcmin=6.5,
        candidates_per_sample=24,
        cutout_size_vis_pixels=2560,
    )
    original = vis_samples.plan_fingerprint(plan.payload())
    changed_input = vis_samples.plan_fingerprint(dataclasses.replace(plan, seed=43).payload())
    stars.write_text("ra,dec\n10,20\n11,21\n")
    changed_stars = vis_samples.plan_fingerprint(plan.payload())

    assert len({original, changed_input, changed_stars}) == 3


def test_cached_sample_requires_matching_parent_release_and_position(tmp_path):
    path = tmp_path / "sky_0000.fits"
    header = fits.Header()
    header["POS_ID"] = 0
    header["VIS_PIX"] = 8
    header["PARENT"] = "parent-1"
    header["RELEASE"] = "Q1_R1"
    header["HIERARCH MOSAIC_PRODUCT_OID"] = "oid-1"
    header["PRODTYPE"] = "DpdMerBksMosaic"
    header["RA"] = 10.0
    header["DEC"] = 20.0
    fits.HDUList([
        fits.PrimaryHDU(header=header),
        fits.ImageHDU(np.zeros((9, 7), dtype=np.float32), name="VIS"),
    ]).writeto(path)

    assert vis_samples.cached_shape(str(path), SAMPLE, vis_pixels=8) == [9, 7]
    other_parent = {**SAMPLE, "parent_id": "different-parent"}
    assert vis_samples.cached_shape(str(path), other_parent, vis_pixels=8) is None
    other_release = {**SAMPLE, "parent": {**PARENT, "release_name": "Q1_R2"}}
    assert vis_samples.cached_shape(str(path), other_release, vis_pixels=8) is None
    assert vis_samples.cached_shape(str(path), {**SAMPLE, "ra": 10.1}, vis_pixels=8) is None
