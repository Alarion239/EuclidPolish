"""A batch download of cutouts against a fake archive: files, flags, summary and messages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from euclid_polish.config import Config
from euclid_polish_lab.catalog import archives, downloader
from euclid_polish_lab.catalog.catalog_object import CatalogObject
from euclid_polish_lab.catalog.client import EuclidCatalog
from euclid_polish_lab.catalog.downloader import DownloadConfig

SIZE = 16


def write_cutout(path: str | Path, ra: float, dec: float, *, core: float = 50.0) -> None:
    header = fits.Header()
    header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
    header["CRVAL1"], header["CRVAL2"] = ra, dec
    header["CRPIX1"] = header["CRPIX2"] = SIZE / 2 + 0.5
    header["CDELT1"], header["CDELT2"] = -0.1 / 3600, 0.1 / 3600
    header["CUNIT1"] = header["CUNIT2"] = "deg"
    image = np.random.default_rng(3).normal(10.0, 1.0, (SIZE, SIZE)).astype(np.float32)
    image[SIZE // 2 - 2 : SIZE // 2 + 2, SIZE // 2 - 2 : SIZE // 2 + 2] = core
    fits.PrimaryHDU(image, header).writeto(path, overwrite=True)


class FakeArchive:
    """Answers the tile query and the cutout requests of one test."""

    def __init__(self, *, answers: bool = True) -> None:
        self.answers = answers
        self.requests: list[float] = []

    def launch_job_async(self, _query):
        if not self.answers:
            raise ConnectionError("archive is down")
        tiles = Table(
            {
                "file_path": ["/mosaics"],
                "file_name": ["tile.fits"],
                "tile_index": [77],
                "ra": [150.0],
                "dec": [2.0],
            }
        )
        return type("Job", (), {"get_results": lambda _self: tiles})()

    def get_cutout(self, *, coordinate, output_file, **request):
        assert (request["file_path"], request["id"]) == ("/mosaics/tile.fits", 77)
        ra, dec = float(coordinate.ra.deg), float(coordinate.dec.deg)
        self.requests.append(round(ra, 3))
        if round(ra, 3) == 150.003:
            raise ConnectionError("no cutout")
        displaced = 0.01 if round(ra, 3) == 150.004 else 0.0
        write_cutout(output_file, ra, dec + displaced, core=0.0 if round(ra, 3) == 150.002 else 50.0)


def sky_objects() -> list[CatalogObject]:
    """One object per outcome; the id is also the third decimal of the right ascension."""
    objects = [CatalogObject(ra=150.0 + i / 1000, dec=2.0, id=i, magnitude=18.0) for i in range(9)]
    objects[5].ra = 10.0
    objects[6].ra = float("nan")
    objects[7].set_download_failed(SIZE, band="VIS")
    return objects


@pytest.fixture
def archive(monkeypatch):
    fake = FakeArchive()
    monkeypatch.setattr(archives, "euclid", lambda: fake)
    monkeypatch.setattr(downloader.time, "sleep", lambda _seconds: None)
    return fake


def flags(objects: list[CatalogObject]) -> dict[int | None, str]:
    named = {
        "valid": CatalogObject.is_valid,
        "corrupted": CatalogObject.is_corrupted,
        "failed": CatalogObject.is_download_failed,
    }
    return {o.id: " ".join(name for name, test in named.items() if test(o, SIZE, "VIS")) for o in objects}


def config() -> DownloadConfig:
    return DownloadConfig.for_band("VIS", cutout_size=SIZE)


def test_every_outcome_of_a_batch(tmp_path, archive, capsys):
    objects = sky_objects()
    folder = Path(Config.cutout_dir_for_band("VIS", root=str(tmp_path / Config.CUTOUTS_SUBDIR)))
    folder.mkdir(parents=True)
    write_cutout(folder / "star_0000_16.fits", 150.0, 2.0)
    (folder / "star_0008_16.fits").write_bytes(b"not a FITS file")
    write_cutout(folder / "star_0099_16.fits", 150.0, 2.0)
    progress = []

    result = EuclidCatalog.anonymous().download_cutouts(
        objects,
        str(tmp_path),
        config(),
        show_progress=False,
        progress_cb=lambda done, total, label: progress.append((done, total, label)),
    )

    assert list(result) == [
        "downloaded",
        "valid",
        "corrupted",
        "failed",
        "rejected_ids",
        "unmatched_ids",
        "invalid_coordinate_ids",
        "cutout_size",
        "band",
    ]
    assert sorted(result.pop("rejected_ids")) == [2, 3, 4]
    assert result == {
        "downloaded": 1,
        "valid": 2,
        "corrupted": 4,
        "failed": 3,
        "unmatched_ids": [5],
        "invalid_coordinate_ids": [6],
        "cutout_size": SIZE,
        "band": "VIS",
    }
    assert flags(objects) == {
        0: "valid",
        1: "valid",
        2: "corrupted",
        3: "corrupted",
        4: "corrupted",
        5: "failed",
        6: "failed",
        7: "failed",
        8: "corrupted",
    }
    assert flags(CatalogObject.read(str(tmp_path / Config.CATALOG_FILE))) == flags(objects)
    assert sorted(p.name for p in folder.iterdir()) == [
        "star_0000_16.fits",
        "star_0001_16.fits",
        "star_0099_16.fits",
    ]
    assert sorted(archive.requests) == [150.001, 150.002, 150.003, 150.003, 150.004, 150.004]
    assert [p[:2] for p in progress] == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert sorted(p[2] for p in progress) == ["star_0001", "star_0002", "star_0003", "star_0004"]
    assert [line for line in capsys.readouterr().out.splitlines() if "get_cutout" not in line] == [
        "  ⚠️  1 stars have a missing id or non-finite RA/Dec — skipping and marking failed for VIS size 16",
        "  Resolving mosaic tiles for 5 stars...",
        "  ⚠️  1 stars not covered by any VIS tile — marking failed",
    ]


def test_selected_ids_and_a_second_run(tmp_path, archive, capsys):
    objects = sky_objects()
    client = EuclidCatalog.anonymous()
    first = client.download_cutouts(objects, str(tmp_path), config(), ids=[1, 7], show_progress=False)
    assert (first["downloaded"], first["valid"], first["failed"]) == (1, 1, 1)

    capsys.readouterr()
    again = client.download_cutouts(objects, str(tmp_path), config(), ids=[1, 7], show_progress=False)
    assert again == {
        "downloaded": 0,
        "valid": 1,
        "corrupted": 0,
        "failed": 1,
        "cutout_size": SIZE,
        "band": "VIS",
    }
    assert archive.requests == [150.001]
    assert capsys.readouterr().out == (
        "  VIS: nothing pending, but 1 stars are flagged download_failed — rerun with --retry-failed.\n"
    )

    retried = client.download_cutouts(
        objects, str(tmp_path), config(), ids=[1, 7], show_progress=False, retry_failed=True
    )
    assert (retried["downloaded"], retried["valid"], retried["failed"]) == (1, 2, 0)
    assert "  retry-failed: cleared 1 download_failed flags for VIS (size 16)\n" in capsys.readouterr().out


def test_a_silent_archive_changes_no_flag(tmp_path, archive, capsys):
    archive.answers = False
    objects = sky_objects()
    result = EuclidCatalog.anonymous().download_cutouts(
        objects, str(tmp_path), config(), show_progress=False, retry_failed=True
    )
    assert list(result) == ["downloaded", "valid", "corrupted", "failed", "cutout_size", "band", "error"]
    assert "archive is down" in result.pop("error")
    assert result == {
        "downloaded": 0,
        "valid": 0,
        "corrupted": 0,
        "failed": 1,
        "cutout_size": SIZE,
        "band": "VIS",
    }
    assert flags(objects) == {**dict.fromkeys(range(9), ""), 7: "failed"}
    assert "no star was flagged, run again later" in capsys.readouterr().out
