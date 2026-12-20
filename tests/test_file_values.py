"""Values that may be missing or damaged, checksums of files, and the score of two images."""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from euclid_polish.catalog.catalog_object import _finite_float
from euclid_polish.image import Image
from euclid_polish.image.metrics import psnr
from euclid_polish.io.checksums import file_sha256
from euclid_polish.io.tolerant import as_flag, finite, read_json, truthy
from euclid_polish.observability.resource_advisor.slurm_text import parse_float


@pytest.mark.parametrize("value", [None, "", " ", "abc", "nan", math.nan, math.inf, "-inf", [1.0]])
def test_what_is_not_a_finite_number_reads_as_none(value):
    assert finite(value) is None
    assert parse_float(value) is None


@pytest.mark.parametrize("value", ["1.5", " 1.5 ", 1.5, np.float32(1.5)])
def test_a_finite_number_reads_as_a_float(value):
    assert finite(value) == 1.5
    assert type(finite(value)) is float
    assert parse_float(value) == 1.5


def test_a_flag_is_no_number_in_a_job_record():
    assert parse_float(True) is None


def test_a_masked_cell_of_a_catalog_table_is_missing(recwarn):
    column = np.ma.array([1.0, 2.0], mask=[False, True])
    assert [_finite_float(value) for value in column] == [1.0, None]
    assert not recwarn.list


def test_recorded_flags():
    assert all(truthy(value) for value in (True, 1, "1", "1.0", "True", " yes ", "on"))
    assert not any(truthy(value) for value in (False, 0, None, "", "0", "no", "false"))


def test_a_typed_flag_is_yes_no_or_not_understood():
    assert [as_flag(value) for value in (True, "1", " Yes ", "on", "TRUE")] == [True] * 5
    assert [as_flag(value) for value in (False, "0", "no", "off", "False")] == [False] * 5
    assert [as_flag(value) for value in (None, "", "maybe", "1.0")] == [None] * 4


def test_a_typed_flag_is_yes_no_or_not_understood():
    assert [as_flag(value) for value in (True, "1", " Yes ", "on", "TRUE")] == [True] * 5
    assert [as_flag(value) for value in (False, "0", "no", "off", "False")] == [False] * 5
    assert [as_flag(value) for value in (None, "", "maybe", "1.0")] == [None] * 4


def test_a_file_without_an_object_reads_as_none(tmp_path):
    path = tmp_path / "state.json"
    assert read_json(path) is None
    for text in ("{", "[1]", "\xff"):
        path.write_text(text, encoding="latin-1")
        assert read_json(path) is None
    path.write_text('{"a": 1}')
    assert read_json(path) == {"a": 1}


def test_the_checksum_of_a_file_is_that_of_its_bytes(tmp_path):
    content = np.random.default_rng(0).bytes(3_000_001)
    path = tmp_path / "product.bin"
    path.write_bytes(content)
    assert file_sha256(path) == file_sha256(str(path)) == hashlib.sha256(content).hexdigest()


def test_psnr_compares_the_common_region_in_float64():
    truth = np.zeros((6, 8, 2), np.float32)
    image = np.full((6, 7, 2), 2.0, np.float32)
    assert psnr(image, truth, 200.0) == pytest.approx(40.0)
    assert psnr(truth, truth, 200.0) == math.inf


def test_the_score_of_an_image_uses_its_own_range():
    data = np.linspace(0.0, 10.0, 32, dtype=np.float32).reshape(4, 4, 2)
    image = Image(data=data, pixel_scale_arcsec=0.05, band_names=("a", "b"), is_clean=True)
    other = Image(data=data + 1.0, pixel_scale_arcsec=0.05, band_names=("a", "b"), is_clean=True)
    assert image.psnr_against(other) == pytest.approx(20.0, abs=1e-5)
    with pytest.raises(ValueError, match="shape mismatch"):
        image.psnr_against(Image(data=data[:3], pixel_scale_arcsec=0.05, band_names=("a", "b"), is_clean=True))
