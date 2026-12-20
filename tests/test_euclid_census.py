"""The census of Euclid sources: cone positions, archive queries, cached rows and redshift PDFs."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from euclid_polish.population import archive
from euclid_polish.population.census import columns, query, redshift_pdf
from euclid_polish.population.census.cones import select_star_cone_centers
from euclid_polish.population.census.files import CATALOG_VERSION
from euclid_polish.population.census.query import query_euclid_population
from euclid_polish.population.joint_galaxy import LF_Z_EDGES


def test_star_cone_centers_are_seeded_random_and_non_overlapping(tmp_path):
    stars = tmp_path / "stars.csv"
    stars.write_text(
        "id,ra,dec,magnitude\n"
        "a,0.0,0.0,18\n"
        "b,0.1,0.0,19\n"
        "c,10.0,0.0,20\n"
        "d,20.0,0.0,21\n"
        "e,30.0,0.0,22\n"
        "f,40.0,0.0,23\n"
    )

    first = select_star_cone_centers(
        count=4, radius_arcmin=10.0, stars_csv=stars, seed=17,
    )
    replay = select_star_cone_centers(
        count=4, radius_arcmin=10.0, stars_csv=stars, seed=17,
    )

    assert first == replay
    assert len({row["star_id"] for row in first}) == 4
    assert not {"a", "b"}.issubset({row["star_id"] for row in first})


def test_euclid_population_query_keeps_classifier_uncertainty_and_photometry(
    tmp_path, monkeypatch
):
    rows = [
        {
            "object_id": 1, "right_ascension": 10.0, "declination": 20.0,
            "point_like_flag": 1, "extended_flag": None,
            "point_like_prob": 0.99, "extended_prob": 0.01,
            "flux_vis_psf": 10.0, "fluxerr_vis_psf": 1.0,
            "flux_vis_1fwhm_aper": 7.0, "fluxerr_vis_1fwhm_aper": 0.5,
            "flux_vis_2fwhm_aper": 10.0, "fluxerr_vis_2fwhm_aper": 0.7,
            "flux_vis_3fwhm_aper": 12.0, "flux_y_3fwhm_aper": 10.0,
            "flux_j_3fwhm_aper": 8.0, "flux_h_3fwhm_aper": 6.0,
            "flux_vis_4fwhm_aper": 13.0, "fluxerr_vis_4fwhm_aper": 1.0,
            "flux_detection_total": 14.0, "fluxerr_detection_total": 1.1,
            "flux_vis_sersic": 14.5, "fluxerr_vis_sersic": 1.2,
            "vis_det": 1, "det_quality_flag": 0,
        },
        {
            "object_id": 2, "right_ascension": 10.1, "declination": 20.1,
            "point_like_flag": None, "extended_flag": 1,
            "point_like_prob": 0.02, "extended_prob": 0.98,
            "flux_vis_psf": 5.0, "fluxerr_vis_psf": 1.0,
        },
        {
            "object_id": 3, "right_ascension": 10.2, "declination": 20.2,
            "point_like_flag": None, "extended_flag": None,
            "point_like_prob": 0.45, "extended_prob": 0.55,
            "flux_vis_psf": 2.0, "fluxerr_vis_psf": 1.0,
            "flux_vis_3fwhm_aper": 2.0,
        },
    ]
    captured = {}

    class FakeJob:
        def get_results(self):
            return rows

    def launch(query):
        captured["query"] = query
        return FakeJob()

    catalog_path = tmp_path / "euclid_population.csv"
    meta_path = tmp_path / "euclid_population_meta.json"
    monkeypatch.setattr(archive.Euclid, "launch_job_async", launch)
    monkeypatch.setattr(query, "euclid_catalog_path", lambda: catalog_path)
    monkeypatch.setattr(query, "euclid_catalog_meta_path", lambda: meta_path)

    meta = query_euclid_population(10.0, 20.0, 1.0)

    assert meta["catalog_version"] == CATALOG_VERSION
    assert meta["counts"] == {"star": 1, "galaxy": 1, "unknown": 1}
    assert "point_like_prob" in captured["query"]
    for multiple in (1, 2, 3, 4):
        assert f"flux_h_{multiple}fwhm_aper" in captured["query"]
    written = list(csv.DictReader(catalog_path.open()))
    assert [row["type"] for row in written] == ["star", "galaxy", "unknown"]
    assert float(written[0]["vis_y_color"]) != 0
    assert float(written[0]["flux_vis_1fwhm_aper_uJy"]) == 7.0
    assert float(written[0]["flux_vis_4fwhm_aper_uJy"]) == 13.0
    assert float(written[0]["flux_vis_aper_uJy"]) == 12.0
    assert float(written[0]["flux_detection_total_uJy"]) == 14.0
    assert float(written[0]["flux_vis_sersic_uJy"]) == 14.5


def test_euclid_population_query_retains_curated_mer_and_morphology_schema(
    tmp_path, monkeypatch,
):
    row = {
        "object_id": 7,
        "right_ascension": 10.0,
        "declination": 20.0,
        "point_like_prob": 0.05,
        "extended_prob": 0.95,
        "flux_vis_psf": 5.0,
        "fluxerr_vis_psf": 0.5,
        "flux_vis_3fwhm_aper": 5.0,
        "fluxerr_vis_3fwhm_aper": 0.5,
    }
    row.update({
        key: float(index + 1)
        for index, key in enumerate(columns.EUCLID_MER_STUDY_COLUMNS)
    })
    row.update({
        key: float(index + 101)
        for index, key in enumerate(
            columns.EUCLID_MORPHOLOGY_STUDY_COLUMNS
        )
    })
    # Preserve meaningful classifier flags after filling the numeric contract.
    row.update({
        "point_like_flag": None,
        "extended_flag": 1,
        "spurious_flag": 0,
        "deblended_flag": 1,
        "flag_vis": 0,
    })

    class FakeJob:
        def get_results(self):
            return [row]

    queries = []
    catalog_path = tmp_path / "euclid_population.csv"
    meta_path = tmp_path / "euclid_population_meta.json"
    monkeypatch.setattr(
        archive.Euclid, "launch_job_async",
        lambda query: queries.append(query) or FakeJob(),
    )

    meta = query_euclid_population(
        10.0, 20.0, 1.0,
        _catalog_path=catalog_path,
        _meta_path=meta_path,
    )
    query = queries[0]
    written = next(csv.DictReader(catalog_path.open()))

    assert "LEFT OUTER JOIN catalogue.mer_morphology AS morph" in query
    for cache_name, archive_name in columns.EUCLID_MER_STUDY_COLUMNS.items():
        assert f"mer.{archive_name} AS {cache_name}" in query
        assert cache_name in written
    for cache_name, archive_name in (
        columns.EUCLID_MORPHOLOGY_STUDY_COLUMNS.items()
    ):
        assert f"morph.{archive_name} AS {cache_name}" in query
        assert cache_name in written
    assert float(written["morph_sersic_vis_radius_arcsec"]) > 0.0
    assert float(written["morph_disk_sersic_disk_radius_arcsec"]) > 0.0
    assert meta["study_schema"]["morphology_table"] == (
        "catalogue.mer_morphology"
    )


def test_euclid_population_query_preserves_cache_on_silent_archive_failure(
    tmp_path, monkeypatch,
):
    catalog_path = tmp_path / "euclid_population.csv"
    meta_path = tmp_path / "euclid_population_meta.json"
    catalog_path.write_text("object_id,type,mag_vis\nold,galaxy,22\n")
    meta_path.write_text('{"sentinel": "old"}')
    monkeypatch.setattr(
        archive.Euclid, "launch_job_async", lambda _query: None,
    )
    monkeypatch.setattr(query, "euclid_catalog_path", lambda: catalog_path)
    monkeypatch.setattr(
        query, "euclid_catalog_meta_path", lambda: meta_path,
    )

    with pytest.raises(RuntimeError, match="failed before returning a job"):
        query_euclid_population(10.0, 20.0, 1.0)

    assert catalog_path.read_text() == "object_id,type,mag_vis\nold,galaxy,22\n"
    assert json.loads(meta_path.read_text()) == {"sentinel": "old"}


def test_euclid_population_query_compacts_phz_pdf_and_physical_columns(
    tmp_path, monkeypatch,
):
    pdf = np.exp(-0.5 * ((redshift_pdf.PHZ_PDF_GRID - 1.2) / 0.15) ** 2)
    rows = [{
        "object_id": 42,
        "right_ascension": 10.0,
        "declination": 20.0,
        "point_like_flag": None,
        "point_like_prob": 0.05,
        "extended_flag": 1,
        "flux_vis_psf": 5.0,
        "fluxerr_vis_psf": 0.5,
        "flux_vis_3fwhm_aper": 5.0,
        "fluxerr_vis_3fwhm_aper": 0.5,
        "phz_star_prob": 0.01,
        "phz_gal_prob": 0.98,
        "phz_qso_prob": 0.08,
        "phz_classification": 2,
        "phz_pdf": pdf,
        "phz_median": 1.2,
        "phz_flags": 0,
        "phz_phys_flags": 0,
        "phz_phys_quality_flag": 0,
        "phz_pp_median_redshift": 1.19,
        "phz_pp_68_redshift": np.asarray([1.05, 1.34]),
        "phz_pp_median_stellarmass": 10.2,
        "phz_pp_68_stellarmass": np.asarray([10.0, 10.4]),
        "phz_pp_median_sfr": 0.2,
        "phz_pp_68_sfr": np.asarray([0.0, 0.4]),
        "phz_pp_median_sfhage": 2.0e9,
        "phz_pp_68_sfhage": np.asarray([1.5e9, 2.5e9]),
        "phz_pp_median_mu": -20.0,
        "phz_pp_68_mu": np.asarray([-20.2, -19.8]),
    }]

    class FakeJob:
        def get_results(self):
            return rows

    catalog_path = tmp_path / "euclid_population.csv"
    meta_path = tmp_path / "euclid_population_meta.json"
    queries = []
    monkeypatch.setattr(
        archive.Euclid, "launch_job_async",
        lambda query: queries.append(query) or FakeJob(),
    )
    monkeypatch.setattr(query, "euclid_catalog_path", lambda: catalog_path)
    monkeypatch.setattr(query, "euclid_catalog_meta_path", lambda: meta_path)

    meta = query_euclid_population(10.0, 20.0, 1.0)
    compact = redshift_pdf.read_phz_pdf_cache(
        tmp_path / "euclid_population_phz_pdf.npz"
    )
    written = next(csv.DictReader(catalog_path.open()))

    assert "catalogue.phz_classification" in queries[0]
    assert "catalogue.phz_photo_z" in queries[0]
    assert "catalogue.phz_physical_parameters" in queries[0]
    assert compact["object_id"].tolist() == ["42"]
    assert compact["probability"].shape == (1, len(LF_Z_EDGES) - 1)
    assert compact["probability"].sum() == pytest.approx(1.0)
    assert float(written["phz_gal_prob"]) == pytest.approx(0.98)
    assert float(written["phz_pp_stellarmass_p16"]) == pytest.approx(10.0)
    assert float(written["phz_pp_sfhage_p84"]) == pytest.approx(2.5e9)
    assert float(written["phz_pp_mu_p16"]) == pytest.approx(-20.2)
    assert meta["phz_pdf_rows"] == 1
    assert meta["phz_quality"]["all_retained_pdfs_normalized"]


def test_archive_vector_parser_accepts_tap_string_arrays():
    np.testing.assert_allclose(
        redshift_pdf.result_vector({"value": "[1.0, 2.5]"}, "value", 2),
        [1.0, 2.5],
    )
    np.testing.assert_allclose(
        redshift_pdf.result_vector({"value": b"{3.0 4.0}"}, "value", 2),
        [3.0, 4.0],
    )
    assert redshift_pdf.result_vector(
        {"value": "[1.0, missing]"}, "value", 2,
    ) is None
    assert redshift_pdf.result_vector(
        {"value": "[1.0, 2.0, 3.0]"}, "value", 2,
    ) is None


def test_euclid_population_query_retries_after_session_refresh(
    tmp_path, monkeypatch,
):
    rows = [{
        "object_id": 1,
        "right_ascension": 10.0,
        "declination": 20.0,
        "point_like_flag": None,
        "extended_flag": 1,
        "flux_vis_psf": 5.0,
        "flux_vis_3fwhm_aper": 5.0,
    }]

    class FakeJob:
        def get_results(self):
            return rows

    jobs = iter([None, FakeJob()])
    refreshes = []
    monkeypatch.setattr(
        archive.Euclid, "launch_job_async", lambda _query: next(jobs),
    )
    monkeypatch.setattr(
        query, "euclid_catalog_path", lambda: tmp_path / "catalog.csv",
    )
    monkeypatch.setattr(
        query, "euclid_catalog_meta_path", lambda: tmp_path / "meta.json",
    )

    meta = query_euclid_population(
        10.0, 20.0, 1.0,
        relogin=lambda: refreshes.append(True) or True,
    )

    assert refreshes == [True]
    assert meta["rows"] == 1


def test_multi_cone_failure_preserves_complete_previous_cache(
    tmp_path, monkeypatch,
):
    catalog_path = tmp_path / "euclid_population.csv"
    meta_path = tmp_path / "euclid_population_meta.json"
    original_catalog = "object_id,type,mag_vis\nold,galaxy,22\n"
    original_meta = '{"sentinel": "old"}'
    catalog_path.write_text(original_catalog)
    meta_path.write_text(original_meta)
    centers = [
        {"star_id": "a", "ra": 10.0, "dec": 20.0, "magnitude": 18.0},
        {"star_id": "b", "ra": 30.0, "dec": 40.0, "magnitude": 19.0},
    ]
    rows = [{
        "object_id": 1,
        "right_ascension": 10.0,
        "declination": 20.0,
        "point_like_flag": None,
        "extended_flag": 1,
        "flux_vis_psf": 5.0,
        "flux_vis_3fwhm_aper": 5.0,
    }]

    class FakeJob:
        def get_results(self):
            return rows

    jobs = iter([FakeJob(), None])
    monkeypatch.setattr(
        archive.Euclid, "launch_job_async", lambda _query: next(jobs),
    )
    monkeypatch.setattr(
        query, "select_star_cone_centers", lambda **_kwargs: centers,
    )
    monkeypatch.setattr(query, "euclid_catalog_path", lambda: catalog_path)
    monkeypatch.setattr(
        query, "euclid_catalog_meta_path", lambda: meta_path,
    )

    with pytest.raises(RuntimeError, match="failed before returning a job"):
        query.query_euclid_population_multi(count=2, radius_arcmin=1.0)

    assert catalog_path.read_text() == original_catalog
    assert meta_path.read_text() == original_meta


def test_multi_cone_meta_reports_the_four_band_sersic_columns_it_keeps(
    tmp_path, monkeypatch,
):
    catalog_path = tmp_path / "euclid_population.csv"
    meta_path = tmp_path / "euclid_population_meta.json"
    centers = [
        {"star_id": "a", "ra": 10.0, "dec": 20.0, "magnitude": 18.0},
        {"star_id": "b", "ra": 30.0, "dec": 40.0, "magnitude": 19.0},
    ]

    class FakeJob:
        def __init__(self, object_id):
            self.rows = [{
                "object_id": object_id,
                "right_ascension": 10.0,
                "declination": 20.0,
                "point_like_flag": None,
                "extended_flag": 1,
                "flux_vis_psf": 5.0,
                "flux_vis_3fwhm_aper": 5.0,
            }]

        def get_results(self):
            return self.rows

    jobs = iter([FakeJob(1), FakeJob(2)])
    monkeypatch.setattr(
        archive.Euclid, "launch_job_async", lambda _query: next(jobs),
    )
    monkeypatch.setattr(
        query, "select_star_cone_centers", lambda **_kwargs: centers,
    )
    monkeypatch.setattr(query, "euclid_catalog_path", lambda: catalog_path)
    monkeypatch.setattr(
        query, "euclid_catalog_meta_path", lambda: meta_path,
    )

    meta = query.query_euclid_population_multi(count=2, radius_arcmin=1.0)

    with catalog_path.open(newline="") as handle:
        header = next(csv.reader(handle))
    # The aggregated CSV keeps every per-cone study column, including the
    # segmentation and Y/J/H Sérsic fluxes, so the note must say so.
    assert {"flux_segmentation_uJy", "flux_vis_sersic_uJy", "flux_y_sersic_uJy",
            "flux_j_sersic_uJy", "flux_h_sersic_uJy"} <= set(header)
    assert "four-band Sérsic" in meta["photometry"]
    assert "segmentation" in meta["photometry"]
    assert "VIS Sérsic" not in meta["photometry"]
