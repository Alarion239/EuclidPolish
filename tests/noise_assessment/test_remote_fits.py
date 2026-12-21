"""Byte-range access to a multi-extension FITS file, against a server that reads a local file."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish_lab.noise_assessment.archive import RemoteFits
from euclid_polish_lab.noise_assessment.exposures import read_psf

SIDE = 60
SCALE_DEG = 0.3 / 3600


class RangeServer:
    """Stands for the archive: answers ``Range`` requests from one file."""

    def __init__(self, path):
        self.path = path

    def cached(self, _url, *, headers=None, max_bytes=None, suffix=".bin"):
        if headers is None:
            return self.path, {}
        start, stop = (int(v) for v in headers["Range"].removeprefix("bytes=").split("-"))
        assert stop - start < max_bytes
        part = self.path.with_name(f"part_{start}_{stop}{suffix}")
        content = self.path.read_bytes()[start : stop + 1].ljust(stop + 1 - start, b" ")
        part.write_bytes(content)
        return part, {"http_status": 206, "content_range": f"bytes {start}-{stop}/*", "etag": "one"}


def detector_header(index: int) -> fits.Header:
    """Sixteen detectors in rows of four, 70 pixels apart."""
    header = fits.Header()
    header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
    header["CRVAL1"], header["CRVAL2"] = 150.0, 2.0
    row, column = divmod(index, 4)
    header["CRPIX1"], header["CRPIX2"] = 30.5 - 70 * column, 30.5 - 70 * row
    header["CDELT1"], header["CDELT2"] = -SCALE_DEG, SCALE_DEG
    return header


@pytest.fixture
def frame(tmp_path):
    primary = fits.PrimaryHDU()
    primary.header["INSTRUME"] = "NISP"
    hdus = [primary]
    for index in range(16):
        header = detector_header(index)
        for kind, dtype in (("SCI", np.float32), ("RMS", np.float32), ("DQ", np.int16)):
            image = np.full((SIDE, SIDE), index, dtype=dtype)
            hdus.append(fits.ImageHDU(image, header, name=f"DET{index}.{kind}"))
    path = tmp_path / "frame.fits"
    fits.HDUList(hdus).writeto(path)
    return path


def test_headers_name_where_the_data_and_the_next_extension_start(frame):
    remote = RemoteFits(RangeServer(frame), "https://example.invalid/frame.fits")
    with fits.open(frame) as hdus:
        expected = [(hdu.header.get("EXTNAME"), hdu.fileinfo()["datLoc"]) for hdu in hdus]
        spans = [hdu.fileinfo()["datSpan"] for hdu in hdus]
    offset = 0
    for (name, start), span in zip(expected, spans, strict=True):
        header, data_start, offset = remote.header_at(offset)
        assert (header.get("EXTNAME"), data_start, offset) == (name, start, start + span)


def test_the_detector_that_covers_a_position_is_found(frame):
    remote = RemoteFits(RangeServer(frame), "https://example.invalid/frame.fits")
    index = 6
    pixel = np.array([2, 1]) * 70
    ra = 150.0 - pixel[0] * SCALE_DEG / np.cos(np.radians(2.0))
    dec = 2.0 + pixel[1] * SCALE_DEG
    _, detector, header, offset, x0, y0, stride = remote.detector(ra, dec, 20)
    with fits.open(frame) as hdus:
        start = hdus[f"DET{index}.SCI"].fileinfo()
        first, second = hdus["DET0.SCI"].fileinfo(), hdus["DET1.SCI"].fileinfo()
    assert (detector, header["EXTNAME"], offset) == (index, f"DET{index}.SCI", start["datLoc"])
    assert stride == second["hdrLoc"] - first["hdrLoc"]
    assert abs(x0 - 19) <= 1
    assert abs(y0 - 19) <= 1


def test_a_vis_psf_is_the_cell_of_the_patch(tmp_path):
    grid = np.ones((189, 189), dtype=np.float32)
    grid[2 * 21 : 3 * 21, 4 * 21 : 5 * 21] = np.arange(21 * 21).reshape(21, 21) + 1
    path = tmp_path / "psf.fits"
    primary = fits.PrimaryHDU()
    primary.header["OVERSAMP"] = 1
    fits.HDUList([primary, fits.ImageHDU(grid, name="CCD1.E")]).writeto(path)
    psf, record = read_psf(
        RangeServer(path), {"access_url": "https://example.invalid/psf.fits"}, "CCD1.E",
        {"NAXIS1": 900, "NAXIS2": 900}, {}, 440, 240, 20, "VIS")[:2]
    assert record["grid_index_yx"] == [2, 4]
    expected = np.arange(21 * 21).reshape(21, 21) + 1.0
    np.testing.assert_allclose(psf, expected / expected.sum(), rtol=1e-6)
