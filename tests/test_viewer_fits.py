"""The viewer's FITS export (services/cutout/static/fits.js), read back with astropy.

The cutouts must look like Euclid's own MER mosaics: the mosaic header card for card
(CONTINUE strings and COMMENTs included), only NAXIS/CRPIX (and for POLISH's 2× grid
the CD matrix) changed, so that every cutout pixel maps to the same sky as the mosaic
pixels it came from. A stored zip of several files must open with zipfile."""
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

fits = pytest.importorskip("astropy.io.fits")
WCS = pytest.importorskip("astropy.wcs").WCS

WRITER = Path(__file__).with_name("viewer_fits_write.mjs")
X0, Y0, W, H = 37, 21, 30, 17


def _mosaic_header() -> fits.Header:
    hdr = fits.Header()
    hdr["SIMPLE"] = True
    hdr["BITPIX"] = -32
    hdr["NAXIS"] = 2
    hdr["NAXIS1"], hdr["NAXIS2"] = 19200, 19200
    hdr["EQUINOX"] = (2000.0, "Mean equinox")
    hdr["RADESYS"] = ("ICRS", "Astrometric system")
    hdr["CTYPE1"], hdr["CTYPE2"] = "RA---TAN", "DEC--TAN"
    hdr["CRVAL1"], hdr["CRVAL2"] = 273.6203842, 68.5
    hdr["CRPIX1"], hdr["CRPIX2"] = (9600, "Reference pixel on this axis"), 9600
    hdr["CD1_1"], hdr["CD1_2"] = (-2.777777777778e-05, "Linear projection matrix"), 0.0
    hdr["CD2_1"], hdr["CD2_2"] = 0.0, 2.777777777778e-05
    hdr.add_comment("")
    hdr["BUNIT"] = ("ADU/s", "Pixel data unit")
    hdr["MAGZERO"] = (24.5, "AB zeropoint")
    hdr["FILTER"] = ("VIS", "the filter name")
    hdr["PPOID"] = ("MER_ProcessTile_EUCLID_2.0.32-DATA_RELEASE_DEEP-trochequ-PLAN-000001-GLSHWS6I-"
                    "20250728-151333-120", "pipeline PPOID")                      # a CONTINUE string
    hdr["DATASETR"] = "DR1_R2"
    return hdr


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_cutouts_read_back_with_the_mosaic_wcs(tmp_path):
    mosaic = _mosaic_header()
    (tmp_path / "mosaic.hdr").write_text(mosaic.tostring())
    r = subprocess.run(["node", "--no-warnings", str(WRITER), str(tmp_path / "mosaic.hdr"), str(tmp_path),
                        str(X0), str(Y0), str(W), str(H)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    wm = WCS(mosaic)
    rows, cols = np.mgrid[0:H, 0:W]
    expect = (1000 * (Y0 + rows) + X0 + cols).astype(np.float32)

    with fits.open(tmp_path / "euclid.fits") as hdul:
        hdul.verify("exception")
        hdr, data = hdul[0].header, hdul[0].data
        assert data.dtype.byteorder in (">", "|") and data.dtype.itemsize == 4
        assert data.shape == (H, W)
        np.testing.assert_array_equal(data, expect)
        for key in ("MAGZERO", "FILTER", "PPOID", "DATASETR", "BUNIT", "EQUINOX", "RADESYS"):
            assert hdr[key] == mosaic[key], key
        assert hdr.comments["CRPIX1"] == "Reference pixel on this axis"
        assert hdr["CUTX0"] == X0 + 1
        assert "".join(hdr["HISTORY"]).replace(" ", "").startswith("Cutoutof" + "EUC_MER_BGSUB")
        # Cutout pixel (c, r) is mosaic pixel (x0 + c, y0 + r).
        sky = WCS(hdr).all_pix2world(cols.ravel(), rows.ravel(), 0)
        ref = wm.all_pix2world(cols.ravel() + X0, rows.ravel() + Y0, 0)
        assert np.max(np.abs(np.array(sky) - np.array(ref))) * 3.6e6 < 1e-3      # mas

    with fits.open(tmp_path / "polish.fits") as hdul:
        hdul.verify("exception")
        hdr, data = hdul[0].header, hdul[0].data
        assert data.shape == (2 * H, 2 * W) and hdr["SRFACTOR"] == 2
        assert hdr["CD2_2"] == pytest.approx(mosaic["CD2_2"] / 2, rel=1e-12)
        assert hdr["MAGZERO"] == mosaic["MAGZERO"]
        np.testing.assert_allclose(data.reshape(H, 2, W, 2).sum(axis=(1, 3)), expect, rtol=1e-6)
        # POLISH pixel k covers mosaic pixels [k/2, (k+1)/2) in edge coordinates: its
        # centre is mosaic 0-based coordinate (k + ½)/2 − ½.
        k_rows, k_cols = np.mgrid[0:2 * H, 0:2 * W]
        sky = WCS(hdr).all_pix2world(k_cols.ravel(), k_rows.ravel(), 0)
        ref = wm.all_pix2world((k_cols.ravel() + 0.5) / 2 - 0.5 + X0, (k_rows.ravel() + 0.5) / 2 - 0.5 + Y0, 0)
        assert np.max(np.abs(np.array(sky) - np.array(ref))) * 3.6e6 < 1e-3

    # One file: an empty primary HDU, then each image as an extension whose header and
    # data are those of its single-image file.
    with fits.open(tmp_path / "combined.fits") as hdul, \
            fits.open(tmp_path / "euclid.fits") as e, fits.open(tmp_path / "polish.fits") as p:
        hdul.verify("exception")
        assert [h.name for h in hdul] == ["PRIMARY", "EUCLID_VIS", "POLISH_VIS"]
        assert hdul[0].data is None and hdul[0].header["NEXTEND"] == 2
        for ext, single in ((hdul[1], e[0]), (hdul[2], p[0])):
            assert ext.header["XTENSION"] == "IMAGE"
            np.testing.assert_array_equal(ext.data, single.data)
            assert WCS(ext.header).to_header() == WCS(single.header).to_header()
            for key in ("MAGZERO", "PPOID", "BUNIT", "CUTX0"):
                assert ext.header[key] == single.header[key], key

    with zipfile.ZipFile(tmp_path / "both.zip") as z:
        assert z.testzip() is None                         # every CRC matches
        assert z.namelist() == ["euclid.fits", "polish.fits"]
        assert z.read("polish.fits") == (tmp_path / "polish.fits").read_bytes()
