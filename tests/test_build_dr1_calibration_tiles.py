"""The program that freezes the DR1 calibration tiles draws the tiles of the stored sample again."""

from __future__ import annotations

import json
import re

from astropy.table import Table

from euclid_polish_lab.catalog import archives
from scripts import build_dr1_calibration_tiles as program


class _Archive:
    """Answers the count query with the stored number of rows, and the median for every other tile."""

    def __init__(self, stored: dict) -> None:
        self.rows = {tile["tile"]: tile["rows"] for tile in (*stored["tiles"], *stored["dropped"])}
        self.usual = int(stored["median_rows"])
        self.query = ""

    def launch_job_async(self, query: str) -> _Archive:
        self.query = query
        return self

    def get_results(self) -> Table:
        listed = re.findall(r"\d+", self.query.partition(" IN ")[2])
        counts = {tile: self.rows.get(tile, self.usual) for tile in listed}
        present = [(int(tile), count) for tile, count in counts.items() if count]
        return Table(rows=present, names=("tile_index", "n"))


def test_the_stored_sample_is_drawn_again(monkeypatch, tmp_path, capsys):
    stored = json.loads(program.OUTPUT.read_text())
    archive = _Archive(stored)
    output = tmp_path / "tiles.json"
    index = _index_under(tmp_path)
    monkeypatch.setattr(archives, "euclid", lambda: archive)
    monkeypatch.setattr(program, "OUTPUT", output)
    monkeypatch.setattr(program, "REPO", tmp_path)
    monkeypatch.setattr(program, "INDEX_PATH", index)
    monkeypatch.setattr("sys.argv", ["build_dr1_calibration_tiles.py"])

    assert program.main() == 0

    written = json.loads(output.read_text())
    assert written.keys() == stored.keys()
    assert {key for key in stored if written[key] != stored[key]} <= {"created_at", "median_rows"}
    assert archive.query.startswith(
        "SELECT mer.tile_index, COUNT(*) AS n FROM dr1.mer_catalogue_wide_survey AS mer "
        "WHERE mer.tile_index IN (1")
    assert archive.query.endswith(") GROUP BY mer.tile_index")
    assert "300 tiles, 75.0 deg², 32,275,643 rows; dropped 31;" in capsys.readouterr().out


def _index_under(folder):
    """The index of the cutout service at the same place under ``folder``."""
    link = folder / program.INDEX_PATH.relative_to(program.REPO)
    link.parent.mkdir(parents=True)
    link.symlink_to(program.INDEX_PATH)
    return link
