"""Values of archive tables and headers: masked, numpy and textual ``nan`` values read as missing."""
from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.table import MaskedColumn, Table

from euclid_polish_lab.io import archive_values


@pytest.mark.parametrize("value", [None, np.ma.masked, "--", " nan ", float("nan"), "None", "null", ""])
def test_a_missing_value_is_empty_text_and_no_number(value):
    assert archive_values.text_of(value) == ""
    assert archive_values.number_of(value) is None


def test_text_and_numbers_come_from_numpy_scalars_and_text():
    assert archive_values.text_of(np.str_(" F200W ")) == "F200W"
    assert archive_values.text_of(np.int64(102)) == "102"
    assert archive_values.number_of("1.5") == archive_values.number_of(np.float32(1.5)) == 1.5
    assert archive_values.number_of("inf") is None
    assert archive_values.number_of("F200W") is None


def test_a_safe_name_keeps_only_characters_of_a_file_name():
    assert archive_values.safe_name("jw01/F200W +2") == "jw01-F200W-2"
    assert archive_values.safe_name("//") == "unknown"
    assert archive_values.safe_name(np.ma.masked, "jwst") == "jwst"


def test_the_rows_of_a_table_are_plain_values(tmp_path):
    table = Table({"tile": [1, 2], "name": MaskedColumn(["a", "b"], mask=[False, True])})
    rows = archive_values.table_rows(table)
    assert rows == [{"tile": 1, "name": "a"}, {"tile": 2, "name": None}]
    archive_values.write_json(tmp_path / "rows.json", {"rows": rows, "pixels": np.arange(3), "at": (np.float64(1.5),)})
    assert json.loads((tmp_path / "rows.json").read_text()) == {"rows": rows, "pixels": [0, 1, 2], "at": [1.5]}
    with pytest.raises(ValueError, match="no table"):
        archive_values.table_rows(None)


def test_a_column_is_read_under_the_first_name_that_the_archive_uses():
    assert archive_values.row_value({"file_name": "a", "filename": "b"}, "filename", "file_name") == "b"
    assert archive_values.row_value({}, "filename") is None
