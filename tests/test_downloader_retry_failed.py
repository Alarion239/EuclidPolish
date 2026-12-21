"""``download_failed`` flags: honest reporting + ``--retry-failed`` recovery.

A star outside every mosaic tile is flagged ``download_failed`` and skipped on
later runs, and the early return must report how many are. ``retry_failed``
clears the flags so the stars are re-attempted. A tile query that fails says
nothing about coverage, so it must not change any flag.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import numpy as np
import pytest
from astropy.table import Table

from euclid_polish.config import Config
from euclid_polish_lab.catalog import ArchiveError, downloader
from euclid_polish_lab.catalog.catalog_object import CatalogObject
from euclid_polish_lab.catalog.client import EuclidCatalog
from euclid_polish_lab.catalog.downloader import DownloadConfig

_SIZE = 16


def _seed_all_failed(tmp_path, n):
    """Catalog of ``n`` objects, every one flagged download_failed for VIS@_SIZE,
    with no cutouts on disk. Returns ``(output_dir, objects, EuclidCatalog)``."""
    output_dir = str(tmp_path)
    objects = []
    for i in range(n):
        o = CatalogObject(ra=150.0 + i * 1e-3, dec=2.0 + i * 1e-3, id=i,
                          magnitude=18.0)
        o.set_download_failed(_SIZE, band="VIS")
        objects.append(o)
    CatalogObject.write(objects, os.path.join(output_dir, Config.CATALOG_FILE))
    return output_dir, objects, EuclidCatalog.anonymous()


def _cfg():
    return DownloadConfig.for_band("VIS", cutout_size=_SIZE)


def test_clear_download_failed_primitive():
    o = CatalogObject(ra=1.0, dec=2.0)
    o.set_download_failed(_SIZE, band="VIS")
    assert o.is_download_failed(_SIZE, band="VIS") is True
    o.clear_download_failed(_SIZE, band="VIS")
    assert o.is_download_failed(_SIZE, band="VIS") is False
    # Other bands untouched.
    o.set_download_failed(_SIZE, band="Y_E")
    o.clear_download_failed(_SIZE, band="VIS")
    assert o.is_download_failed(_SIZE, band="Y_E") is True


def test_early_return_reports_failed_count(tmp_path):
    # Every object failed → nothing pending → early return, but it must surface
    # the failed count (not the old misleading failed=0) and download nothing.
    output_dir, objects, cat = _seed_all_failed(tmp_path, 12)
    result = cat.download_cutouts(objects, output_dir, _cfg(), show_progress=False)
    assert result["downloaded"] == 0
    assert result["failed"] == 12
    assert result["valid"] == 0


def test_retry_failed_clears_flags_and_reattempts(tmp_path, monkeypatch):
    output_dir, objects, cat = _seed_all_failed(tmp_path, 8)

    # Stub the network: pretend no tile covers the stars, so they re-flag failed
    # (the point under test is that retry_failed re-entered them as *pending*,
    # i.e. resolution was attempted at all rather than an instant early return).
    calls = {"resolve": 0}

    def fake_resolve(objs, config, *, relogin):
        calls["resolve"] += 1
        return {}                       # nothing covered → all re-flag failed

    with patch("euclid_polish_lab.catalog.cutout_batch.resolve_mosaics", fake_resolve):
        result = cat.download_cutouts(objects, output_dir, _cfg(),
                                      show_progress=False, retry_failed=True)
    assert calls["resolve"] == 1        # we got past the early return
    assert result["downloaded"] == 0
    # Persisted catalog: the objects are re-flagged failed (genuinely uncovered).
    reloaded = CatalogObject.read(os.path.join(output_dir, Config.CATALOG_FILE))
    assert all(o.is_download_failed(_SIZE, band="VIS") for o in reloaded)


def test_no_retry_takes_early_return_without_resolving(tmp_path, monkeypatch):
    output_dir, objects, cat = _seed_all_failed(tmp_path, 8)
    called = {"resolve": False}

    def fake_resolve(objs, config, *, relogin):
        called["resolve"] = True
        return {}

    with patch("euclid_polish_lab.catalog.cutout_batch.resolve_mosaics", fake_resolve):
        cat.download_cutouts(objects, output_dir, _cfg(),
                             show_progress=False, retry_failed=False)
    assert called["resolve"] is False   # never resolved — all stayed failed


def test_nonfinite_coordinates_are_skipped_without_aborting_band(tmp_path):
    output_dir = str(tmp_path)
    objects = [
        CatalogObject(ra=150.0, dec=2.0, id=0, magnitude=18.0),
        CatalogObject(ra=np.nan, dec=2.1, id=1, magnitude=18.0),
        CatalogObject(ra=150.2, dec=np.inf, id=2, magnitude=18.0),
    ]
    catalog_path = os.path.join(output_dir, Config.CATALOG_FILE)
    CatalogObject.write(objects, catalog_path)
    cat = EuclidCatalog.anonymous()

    seen_ids = []

    def fake_resolve(objs, config, *, relogin):
        seen_ids.extend(o.id for o in objs)
        return {}                       # valid row is simply uncovered

    with patch("euclid_polish_lab.catalog.cutout_batch.resolve_mosaics", fake_resolve):
        result = cat.download_cutouts(
            objects, output_dir, _cfg(), show_progress=False)

    assert seen_ids == [0]              # NaN/Inf rows never reach SkyCoord
    assert result["downloaded"] == 0
    assert result["failed"] == 3
    assert result["invalid_coordinate_ids"] == [1, 2]
    reloaded = CatalogObject.read(catalog_path)
    assert all(o.is_download_failed(_SIZE, band="VIS") for o in reloaded)


def test_missing_id_is_skipped_and_marked_failed(tmp_path):
    output_dir = str(tmp_path)
    missing_id = CatalogObject(ra=150.0, dec=2.0, id=None, magnitude=18.0)
    catalog_path = os.path.join(output_dir, Config.CATALOG_FILE)
    CatalogObject.write([missing_id], catalog_path)
    cat = EuclidCatalog.anonymous()

    seen = []

    def fake_resolve(objs, config, *, relogin):
        seen.extend(objs)
        return {}

    with patch("euclid_polish_lab.catalog.cutout_batch.resolve_mosaics", fake_resolve):
        result = cat.download_cutouts(
            [missing_id], output_dir, _cfg(), show_progress=False)

    assert seen == []
    assert result["failed"] == 1
    assert missing_id.is_download_failed(_SIZE, band="VIS")


def _fresh_catalog(tmp_path, n=3):
    objects = [CatalogObject(ra=150.0 + i * 1e-3, dec=2.0, id=i, magnitude=18.0) for i in range(n)]
    return str(tmp_path), objects, EuclidCatalog.anonymous()


@pytest.mark.parametrize("retry_failed", [False, True])
def test_failed_archive_query_changes_no_flag(tmp_path, monkeypatch, retry_failed):
    output_dir, objects, cat = _fresh_catalog(tmp_path)
    objects[0].set_download_failed(_SIZE, band="VIS")
    objects.append(CatalogObject(ra=np.nan, dec=2.0, id=9))
    monkeypatch.setattr(downloader, "query_mosaic_tiles", lambda *a, **k: (None, "session expired"))

    result = cat.download_cutouts(objects, output_dir, _cfg(), show_progress=False,
                                  retry_failed=retry_failed)

    assert "session expired" in result["error"]
    assert result["downloaded"] == 0 and result["failed"] == 1
    for catalog in (objects, CatalogObject.read(os.path.join(output_dir, Config.CATALOG_FILE))):
        assert [o.is_download_failed(_SIZE, band="VIS") for o in catalog] == [True, False, False, False]


def test_uncovered_star_is_still_marked_failed(tmp_path, monkeypatch):
    output_dir, objects, cat = _fresh_catalog(tmp_path, n=1)
    far_tile = Table({"file_path": ["/p"], "file_name": ["f"], "tile_index": [1], "ra": [20.0], "dec": [2.0]})
    monkeypatch.setattr(downloader, "query_mosaic_tiles", lambda *a, **k: (far_tile, ""))
    result = cat.download_cutouts(objects, output_dir, _cfg(), show_progress=False)
    assert "error" not in result and result["unmatched_ids"] == [0]
    assert objects[0].is_download_failed(_SIZE, band="VIS")


def test_resolve_mosaics_raises_when_the_query_fails(monkeypatch):
    monkeypatch.setattr(downloader, "query_mosaic_tiles", lambda *a, **k: (None, "TAP down"))
    with pytest.raises(ArchiveError, match="TAP down"):
        downloader.resolve_mosaics([CatalogObject(ra=1.0, dec=2.0, id=0)], _cfg())
