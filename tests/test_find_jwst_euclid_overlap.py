"""The JWST–Euclid overlap discovery: its pure functions and the script over them."""

from __future__ import annotations

import csv
import json
import logging
from types import SimpleNamespace

import pytest
from astropy.table import Table

from euclid_polish_lab.catalog import archives, jwst_overlap
from euclid_polish_lab.catalog.jwst_overlap import (
    distance_deg,
    is_direct_imaging,
    polygon_from_s_region,
    write_csv,
)


def test_direct_imaging_filter_keeps_nircam_and_excludes_spectroscopy():
    assert is_direct_imaging({"instrument_name": "NIRCAM/IMAGE"})
    assert is_direct_imaging({"instrument_name": "MIRI/IMAGE"})
    assert not is_direct_imaging({"instrument_name": "NIRSPEC/IFU"})
    assert not is_direct_imaging({"instrument_name": "NIRCAM/WFSS"})


def test_polygon_parser_accepts_mast_stc_s_polygon():
    polygon = polygon_from_s_region("POLYGON ICRS 10 20 11 20 11 21 10 21")
    assert polygon == [(10.0, 20.0), (11.0, 20.0), (11.0, 21.0), (10.0, 21.0)]
    esa_polygon = polygon_from_s_region("Polygon 10 20 11 20 11 21 10 21")
    assert esa_polygon == polygon
    assert polygon_from_s_region("CIRCLE ICRS 10 20 1") is None


def test_distance_handles_ra_wrap():
    distance = distance_deg(
        {"ra": 359.5, "dec": 0.0},
        {"target_ra": 0.5, "target_dec": 0.0},
    )
    assert distance == pytest.approx(1.0)


def test_write_csv_has_stable_schema(tmp_path):
    path = tmp_path / "overlap.csv"
    write_csv(path, [{"euclid_tile_index": "123", "jwst_archive": "mast"}])
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["euclid_tile_index"] == "123"
    assert rows[0]["jwst_archive"] == "mast"
    assert "jwst_s_region" in rows[0]


@pytest.mark.parametrize("left_by_an_earlier_version", [False, True])
def test_a_failed_overlap_query_is_asked_again(tmp_path, monkeypatch, caplog, left_by_an_earlier_version):
    jwst = {"obs_id": "jw1", "s_region": "POLYGON ICRS 10 20 11 20 11 21 10 21"}
    if left_by_an_earlier_version:
        cached = tmp_path / "exact" / f"{jwst_overlap.cache_key('jw1')}.json"
        cached.parent.mkdir()
        cached.write_text(json.dumps({"query": "", "error": "ReadTimeout: no answer", "rows": []}))

    def ask():
        return jwst_overlap._euclid_exact_matches(jwst, cache_dir=tmp_path, refresh=False)

    def time_out(_query):
        raise TimeoutError("no answer in 60 s")

    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job_async=time_out))
    with caplog.at_level(logging.WARNING):
        assert ask() is None                       # the caller takes the tiles near the pointing
    assert "jw1" in caplog.text and "no answer in 60 s" in caplog.text

    answer = SimpleNamespace(get_results=lambda: Table({"tile_index": ["102"]}))
    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job_async=lambda _query: answer))
    assert ask() == [{"tile_index": "102"}]
    monkeypatch.setattr(archives, "euclid", lambda: SimpleNamespace(launch_job_async=time_out))
    assert ask() == [{"tile_index": "102"}]        # an answer is kept
