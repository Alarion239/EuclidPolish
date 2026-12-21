"""An empty star catalog reads as no stars; a damaged one is an error and is never overwritten."""

from __future__ import annotations

import pytest

from euclid_polish.config import Config
from euclid_polish.io.damaged import DamagedFileError
from euclid_polish_lab.catalog.catalog_object import CatalogObject, merge_new


def test_header_only_file_is_empty(tmp_path):
    path = tmp_path / Config.CATALOG_FILE
    path.write_text("id,ra,dec,magnitude\n")
    assert CatalogObject.read(str(path)) == []


@pytest.mark.parametrize("content", [
    pytest.param(b"", id="no bytes"),
    pytest.param(b"id,ra,dec\n1,10,20\n2,11,21,9,9\n3,12,22\n", id="row with too many fields"),
    pytest.param(b"\xff\xfe\x00\x81", id="binary"),
    pytest.param(b"id,r\n", id="cut header"),
])
def test_a_damaged_catalog_is_refused_and_kept(tmp_path, content):
    path = tmp_path / Config.CATALOG_FILE
    path.write_bytes(content)
    with pytest.raises(DamagedFileError, match=r"stars\.csv.*rebuild_stars_catalog"):
        stars = CatalogObject.read(str(path))
        merge_new(stars, [CatalogObject(ra=1.0, dec=2.0)])
        CatalogObject.write(stars, str(path))
    assert path.read_bytes() == content
    assert [file.name for file in tmp_path.iterdir()] == [Config.CATALOG_FILE]
