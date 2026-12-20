"""The census of Euclid sources: cone positions, archive queries, cached rows and redshift PDFs."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from euclid_polish.catalog import archives
from euclid_polish.config import Config
from euclid_polish.population.census import collect
from euclid_polish.population.census.collect import (
    query_euclid_population_multi,
    refresh_cached_euclid_population_multi,
)
from euclid_polish.population.census.columns import (
    CENSUS_COLUMNS,
    EUCLID_MER_STUDY_COLUMNS,
    EUCLID_MORPHOLOGY_STUDY_COLUMNS,
)
from euclid_polish.population.census.cones import select_star_cone_centers
from euclid_polish.population.census.files import (
    CATALOG_VERSION,
    euclid_catalog_meta_path,
    euclid_catalog_path,
    euclid_phz_pdf_path,
)
from euclid_polish.population.census.redshift_pdf import PHZ_PDF_GRID, rebin_redshift_pdf
from euclid_polish.population.census.rows import result_vector
from euclid_polish.population.joint_galaxy import LF_Z_EDGES
from euclid_polish.sky.observation.calibration_release import RELEASE_ENV

ONE_CONE = ({"star_id": "a", "ra": 10.0, "dec": 20.0, "magnitude": 18.0},)
TWO_CONES = (*ONE_CONE, {"star_id": "b", "ra": 30.0, "dec": 40.0, "magnitude": 19.0})


def source(object_id: int, **values) -> dict:
    """An archive row of a galaxy with the given columns."""
    return {
        "object_id": object_id, "right_ascension": 10.0, "declination": 20.0,
        "point_like_flag": None, "extended_flag": 1, "point_like_prob": 0.02, "extended_prob": 0.98,
        "flux_vis_psf": 5.0, "fluxerr_vis_psf": 0.5,
        "flux_vis_3fwhm_aper": 5.0, "fluxerr_vis_3fwhm_aper": 0.5, **values,
    }


class FakeArchive:
    """Answers each query with the next table; ``None`` refuses the query."""

    def __init__(self):
        self.answers: list = []
        self.queries: list[str] = []

    def launch_job_async(self, query):
        self.queries.append(query)
        answer = self.answers.pop(0)
        return None if answer is None else self._Job(answer)

    class _Job:
        def __init__(self, rows):
            self._rows = rows

        def get_results(self):
            return self._rows


@pytest.fixture
def euclid(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path))
    monkeypatch.delenv(RELEASE_ENV, raising=False)
    fake = FakeArchive()
    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job_async=fake.launch_job_async))
    return fake


def cached_rows() -> list[dict[str, str]]:
    with euclid_catalog_path().open(newline="") as handle:
        return list(csv.DictReader(handle))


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

    first = select_star_cone_centers(count=4, radius_arcmin=10.0, stars_csv=stars, seed=17)
    replay = select_star_cone_centers(count=4, radius_arcmin=10.0, stars_csv=stars, seed=17)

    assert first == replay
    assert len({row["star_id"] for row in first}) == 4
    assert not {"a", "b"}.issubset({row["star_id"] for row in first})


def test_cone_centers_report_why_they_cannot_be_chosen(tmp_path):
    stars = tmp_path / "stars.csv"
    stars.write_text("id,ra,dec,magnitude\na,0.0,0.0,18\nb,0.1,0.0,19\nc,bad,0.0,19\n")

    with pytest.raises(ValueError, match="only 2 unique star positions"):
        select_star_cone_centers(count=3, stars_csv=stars)
    with pytest.raises(ValueError, match="Only 1 non-overlapping cones"):
        select_star_cone_centers(count=2, radius_arcmin=10.0, stars_csv=stars)
    with pytest.raises(ValueError, match="at least 1"):
        select_star_cone_centers(count=0, stars_csv=stars)


def test_rows_keep_the_class_probabilities_and_every_aperture(euclid):
    euclid.answers = [[
        source(
            1, point_like_flag=1, extended_flag=None, point_like_prob=0.99, flux_vis_psf=10.0,
            flux_vis_1fwhm_aper=7.0, flux_vis_3fwhm_aper=12.0, flux_y_3fwhm_aper=10.0,
            flux_vis_4fwhm_aper=13.0, flux_detection_total=14.0, flux_vis_sersic=14.5,
        ),
        source(2, flux_vis_3fwhm_aper=None),
        source(3, extended_flag=None, point_like_prob=np.ma.masked),
        source(4, flux_vis_psf=-1.0),
    ]]

    meta = query_euclid_population_multi(centers=ONE_CONE, radius_arcmin=1.0)

    assert meta["catalog_version"] == CATALOG_VERSION
    assert meta["counts"] == {"star": 1, "galaxy": 1, "unknown": 1}
    assert meta["probability_coverage"] == {
        "field": "point_like_prob", "valid_rows": 2, "missing_or_invalid_rows": 1}
    for multiple in (1, 2, 3, 4):
        assert f"flux_h_{multiple}fwhm_aper" in euclid.queries[0]
    star, galaxy, unknown = cached_rows()
    assert tuple(star) == CENSUS_COLUMNS
    assert [row["type"] for row in (star, galaxy, unknown)] == ["star", "galaxy", "unknown"]
    assert float(star["vis_y_color"]) == pytest.approx(-2.5 * np.log10(1.2))
    assert float(star["flux_vis_1fwhm_aper_uJy"]) == 7.0
    assert float(star["flux_vis_4fwhm_aper_uJy"]) == 13.0
    assert float(star["flux_vis_aper_uJy"]) == 12.0
    assert float(star["flux_detection_total_uJy"]) == 14.0
    assert float(star["flux_vis_sersic_uJy"]) == 14.5
    assert galaxy["mag_vis"] == ""
    assert unknown["point_like_prob"] == ""


def test_query_and_rows_have_the_chosen_mer_and_morphology_columns(euclid):
    study = [*EUCLID_MER_STUDY_COLUMNS, *EUCLID_MORPHOLOGY_STUDY_COLUMNS]
    values = {name: float(index + 1) for index, name in enumerate(study)} | {
        "point_like_flag": None, "extended_flag": 1, "spurious_flag": 0, "deblended_flag": 1, "flag_vis": 0}
    euclid.answers = [[source(7, **values)]]

    meta = query_euclid_population_multi(centers=ONE_CONE, radius_arcmin=1.0)

    query, row = euclid.queries[0], cached_rows()[0]
    assert "LEFT OUTER JOIN catalogue.mer_morphology AS morph" in query
    for alias, columns in (("mer", EUCLID_MER_STUDY_COLUMNS), ("morph", EUCLID_MORPHOLOGY_STUDY_COLUMNS)):
        for cache_name, archive_name in columns.items():
            assert f"{alias}.{archive_name} AS {cache_name}" in query
    for name in study:
        assert row[name] == ("" if values[name] is None else str(float(values[name])))
    assert row["deblended"] == "1.0"
    assert "four-band Sérsic" in meta["photometry"]
    assert "segmentation" in meta["photometry"]


def test_redshift_pdf_and_physical_parameters_are_cached(euclid):
    pdf = np.exp(-0.5 * ((PHZ_PDF_GRID - 1.2) / 0.15) ** 2)
    euclid.answers = [[
        source(
            42, phz_gal_prob=0.98, phz_qso_prob=0.08, phz_pdf=pdf, phz_phys_flags=0, phz_phys_quality_flag=0,
            phz_pp_median_stellarmass=10.2, phz_pp_68_stellarmass=np.asarray([10.0, 10.4]),
            phz_pp_median_sfr=0.2, phz_pp_68_sfr=np.asarray([0.0, 0.4]),
            phz_pp_median_sfhage=2.0e9, phz_pp_68_sfhage=np.asarray([1.5e9, 2.5e9]),
            phz_pp_median_mu=-20.0, phz_pp_68_mu=np.asarray([-20.2, -19.8]),
        ),
        source(43, phz_gal_prob=0.5),
    ]]

    meta = query_euclid_population_multi(centers=ONE_CONE, radius_arcmin=1.0)

    for table in ("phz_classification", "phz_photo_z", "phz_physical_parameters"):
        assert f"catalogue.{table}" in euclid.queries[0]
    with np.load(euclid_phz_pdf_path()) as cache:
        assert cache["object_id"].tolist() == ["42"]
        assert cache["probability"].shape == (1, len(LF_Z_EDGES) - 1)
        assert cache["probability"].sum() == pytest.approx(1.0)
    row = cached_rows()[0]
    assert (row["phz_pp_stellarmass_p16"], row["phz_pp_sfhage_p84"]) == ("10.0", "2500000000.0")
    assert (row["phz_pp_mu_p16"], row["phz_pp_redshift_p16"]) == ("-20.2", "")
    assert meta["phz_pdf_rows"] == 1
    coverage = meta["phz_coverage"]
    assert coverage["valid_pdf_fraction"] == pytest.approx(0.98 / 1.48)
    assert coverage["valid_physical_galaxy_weight"] == pytest.approx(0.98)
    assert coverage["qso_overlap_weight"] == pytest.approx(0.98 * 0.08)
    assert meta["phz_quality"]["classification_gate"] is True
    assert meta["phz_quality"]["redshift_pdf_gate"] is False


def test_redshift_pdf_keeps_the_share_inside_the_fit_grid():
    flat = np.ones(PHZ_PDF_GRID.size)
    rebinned = rebin_redshift_pdf(flat)
    assert rebinned is not None
    assert rebinned.probability.sum() == pytest.approx(1.0, abs=1e-6)
    inside = (LF_Z_EDGES[0] <= PHZ_PDF_GRID) & (LF_Z_EDGES[-1] >= PHZ_PDF_GRID)
    assert rebinned.retained == pytest.approx(inside.mean())
    assert rebin_redshift_pdf(None) is None
    assert rebin_redshift_pdf(np.zeros(PHZ_PDF_GRID.size)) is None
    assert rebin_redshift_pdf(-flat) is None


@pytest.mark.parametrize("value, expected", [
    ("[1.0, 2.5]", [1.0, 2.5]),
    (b"{3.0 4.0}", [3.0, 4.0]),
    (np.asarray([5.0, 6.0]), [5.0, 6.0]),
    ("[1.0, missing]", None),
    ("[1.0, 2.0, 3.0]", None),
    (np.ma.masked, None),
])
def test_vector_columns_come_as_arrays_or_text(value, expected):
    found = result_vector({"value": value}, "value", 2)
    assert (None if found is None else found.tolist()) == expected
    assert result_vector({}, "value", 2) is None


def test_a_refused_query_is_sent_again_after_a_new_sign_in(euclid):
    euclid.answers = [None, [source(1)]]
    sign_ins = []

    meta = query_euclid_population_multi(
        centers=ONE_CONE, radius_arcmin=1.0, relogin=lambda: sign_ins.append(True) or True)

    assert sign_ins == [True]
    assert meta["rows"] == 1


@pytest.mark.parametrize("second, error, message", [
    (None, RuntimeError, "failed before returning a job"),
    ("no table", RuntimeError, "returned no result table"),
])
def test_a_failed_cone_keeps_the_previous_cache(euclid, monkeypatch, second, error, message):
    euclid_catalog_path().parent.mkdir(parents=True)
    euclid_catalog_path().write_text("object_id,type,mag_vis\nold,galaxy,22\n")
    euclid_catalog_meta_path().write_text('{"sentinel": "old"}')
    euclid.answers = [[source(1)], second]
    if second is not None:
        tables = iter([[source(1)], None])
        monkeypatch.setattr(FakeArchive._Job, "get_results", lambda _job: next(tables))

    with pytest.raises(error, match=message):
        query_euclid_population_multi(centers=TWO_CONES, radius_arcmin=1.0)

    assert euclid_catalog_path().read_text() == "object_id,type,mag_vis\nold,galaxy,22\n"
    assert json.loads(euclid_catalog_meta_path().read_text()) == {"sentinel": "old"}


def test_cones_without_galaxies_are_refused(euclid):
    euclid.answers = [[source(1, point_like_flag=1)]]
    with pytest.raises(ValueError, match="no usable nonstellar sources"):
        query_euclid_population_multi(centers=ONE_CONE, radius_arcmin=1.0)
    assert not euclid_catalog_path().exists()


def test_a_source_in_two_cones_counts_once_and_a_refresh_uses_the_same_cones(euclid, monkeypatch):
    monkeypatch.setattr(collect, "select_star_cone_centers", lambda **_options: list(TWO_CONES))
    euclid.answers = [[source(1), source(2)], [source(2), source(3)]]

    meta = query_euclid_population_multi(count=2, radius_arcmin=1.0, selection_seed=5)

    assert [(row["object_id"], row["cone_index"]) for row in cached_rows()] == [
        ("1", "0"), ("2", "0"), ("3", "1")]
    assert [cone["rows"] for cone in meta["cones"]] == [2, 2]
    assert json.loads(euclid_catalog_meta_path().read_text()) == meta
    first_queries = list(euclid.queries)

    euclid.answers = [[source(1), source(2)], [source(2), source(3)]]
    steps = []
    assert refresh_cached_euclid_population_multi(progress=lambda *step: steps.append(step)) == meta
    assert euclid.queries == first_queries * 2
    assert steps == [(0, 2, "Euclid cone 1/2"), (1, 2, "Euclid cone 2/2"), (2, 2, "Euclid cones cached")]


def test_a_cone_with_more_sources_than_one_query_returns_is_named(euclid, monkeypatch):
    monkeypatch.setattr(collect, "MAX_CATALOG_ROWS", 3)
    euclid.answers = [[source(1), source(2)], [source(3), source(4), source(5)]]

    with pytest.warns(UserWarning, match="cone 2 of 2"):
        meta = query_euclid_population_multi(centers=TWO_CONES, radius_arcmin=1.0)

    assert meta["warnings"] == [
        "cone 2 of 2 at RA 30.0000, Dec 40.0000 gave 3 rows, the most that one query returns: "
        "the census can miss sources of this cone"]
    assert len(cached_rows()) == 5
    assert json.loads(euclid_catalog_meta_path().read_text()) == meta


def test_a_refresh_needs_saved_cones(euclid):
    with pytest.raises(ValueError, match="no saved multi-cone footprint"):
        refresh_cached_euclid_population_multi()
    with pytest.raises(ValueError, match="no saved centers"):
        query_euclid_population_multi(centers=[])
