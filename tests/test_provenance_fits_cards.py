"""Parent ids in a FITS header: one card holds whole ids only, and bad ids are skipped."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from euclid_polish.image import Image
from euclid_polish.provenance.fits import read_stamp_cards, write_stamp_cards
from euclid_polish.provenance.ids import ProvId
from euclid_polish.provenance.records import Stamp


def _stamp(n_parents):
    return Stamp(id=ProvId("4b1e7a90"), produced_by=ProvId("7f3a9c21"),
                 parents=tuple(ProvId(f"{k + 1:08x}") for k in range(n_parents)), schema_version=3)


@pytest.mark.parametrize("n_parents, kept", [(0, 0), (1, 1), (7, 7), (8, 7), (18, 7)])
def test_the_first_whole_ids_survive(n_parents, kept):
    stamp, header = _stamp(n_parents), fits.Header()
    write_stamp_cards(header, stamp)
    back = read_stamp_cards(header)
    assert back.parents == stamp.parents[:kept]
    assert back.id == stamp.id and back.produced_by == stamp.produced_by


def test_files_with_a_cut_id_still_open():
    header = fits.Header()
    header["PROVID"] = "4b1e7a90"
    header["PRODBY"] = "?"
    header["PROVPAR"] = ",".join(f"{k + 1:08x}" for k in range(8))[:68]
    back = read_stamp_cards(header)
    assert len(back.parents) == 7 and back.produced_by is None


def test_an_image_with_many_parents_reads_back(tmp_path):
    path = str(tmp_path / "x.fits")
    Image(data=np.ones((2, 2, 1), np.float32), pixel_scale_arcsec=0.1, band_names=("VIS",),
          is_clean=True, stamp=_stamp(12)).save_fits(path)
    assert str(Image.from_fits(path).stamp.id) == "4b1e7a90"
