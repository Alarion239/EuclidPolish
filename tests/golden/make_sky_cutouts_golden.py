"""Whole runs of ``scripts/fasrc_download_euclid_sky_cutouts.py`` against an archive made of formulas.

Each run records the exit code or error, the printed text, the progress events and every file it leaves. The
archive stands in for ``Euclid`` of :mod:`euclid_polish_lab.catalog.downloader`, so nothing contacts a service.

Rewrite the reference with ``python -m tests.golden.make_sky_cutouts_golden``, and only when a change of the
downloads is intended.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.io.fits.hdu.base import _ValidHDU
from astropy.table import Table

from euclid_polish.config import Config
from euclid_polish_lab.catalog import archives
from scripts import fasrc_download_euclid_sky_cutouts as script

REFERENCE = Path(__file__).with_name("sky_cutouts.json")
TILE_DEG = 0.5
PIXEL_DEG = 0.1 / 3600.0
#: Pixel offset of each band's mosaic grid, so that the bands need an integer shift to line up.
GRID_SHIFT = {"VIS": 0, "NIR_Y": 7, "NIR_J": -4, "NIR_H": 11}
SOURCE_PIXELS = 1900


def _tile_center(index: int) -> tuple[float, float]:
    """Center of a mosaic tile; the index counts RA steps within rows of constant Dec."""
    row, column = divmod(index, 10_000)
    dec = -90.0 + (row + 0.5) * TILE_DEG
    return (column + 0.5) * TILE_DEG / max(0.05, math.cos(math.radians(dec))), dec


def _tile_at(ra: float, dec: float) -> int:
    row = int((dec + 90.0) // TILE_DEG)
    center_dec = -90.0 + (row + 0.5) * TILE_DEG
    return 10_000 * row + int((ra % 360.0) * max(0.05, math.cos(math.radians(center_dec))) // TILE_DEG)


class FakeArchive:
    """Mosaic tiles on a regular grid. ``refuse`` says which cutout requests fail, and how."""

    def __init__(self) -> None:
        self.queries: list[str] = []
        self.requests: Counter[str] = Counter()
        self.refuse: Callable[[str, float, float, int], str | None] = lambda *_: None

    def launch_job_async(self, query: str) -> Any:
        self.queries.append(query)
        band = re.search(r"filter_name = '(\w+)'", query)
        filter_name = band[1] if band else "VIS"
        circle = re.search(r"CIRCLE\('ICRS', ([\d.-]+), ([\d.-]+)", query)
        if circle:
            rows = self._tiles_near(float(circle[1]), float(circle[2]), filter_name)
        else:
            rows = [self._row(_tile_at(ra, dec), filter_name)
                    for dec in np.arange(64.25, 68.0, TILE_DEG) for ra in np.arange(264.0, 276.0, 0.6)]
        return mock.Mock(get_results=lambda: Table(rows=rows))

    def _tiles_near(self, ra: float, dec: float, filter_name: str) -> list[dict[str, Any]]:
        """The tile of a position, its neighbor, and rows that the script must not accept."""
        tile = _tile_at(ra, dec)
        good = self._row(tile, filter_name)
        if tile % 5 == 0:
            good["fov"] = "CIRCLE ICRS 1 2 3"
        return [self._row(tile + 1, filter_name), {**good, "release_name": "Q0"},
                {**good, "product_type": "Other"}, {**good, "file_name": ""}, good]

    @staticmethod
    def _row(tile: int, filter_name: str) -> dict[str, Any]:
        ra, dec = _tile_center(tile)
        half = TILE_DEG / 2 + 0.02
        half_ra = half / max(0.05, math.cos(math.radians(dec)))
        corners = [(ra - half_ra, dec - half), (ra + half_ra, dec - half),
                   (ra + half_ra, dec + half), (ra - half_ra, dec + half)]
        numbers = [value for corner in [*corners, corners[0]] for value in corner]
        bare = tile % 2 == 0
        return {
            "mosaic_product_oid": f"{filter_name}-{tile}", "release_name": "Q1_R1",
            "product_type": "DpdMerBksMosaic",
            "fov": f"({', '.join(map(str, numbers))})" if bare
            else f"POLYGON ICRS {' '.join(map(str, numbers))}",
            "file_path": f"/archive/{filter_name}", "file_name": f"{tile}.fits", "tile_index": tile,
            "instrument_name": "VIS" if filter_name == "VIS" else "NISP", "filter_name": filter_name,
            "technique": "IMAGE", "ra": ra, "dec": dec,
        }

    def get_cutout(self, *, file_path: str, instrument: str, id: Any, coordinate: Any, radius: Any,
                   output_file: str) -> None:
        filter_name = file_path.split("/")[2]
        ra, dec = float(coordinate.ra.deg), float(coordinate.dec.deg)
        key = f"{filter_name} {ra:.5f} {dec:.5f}"
        self.requests[key] += 1
        refusal = self.refuse(filter_name, ra, dec, self.requests[key])
        if refusal == "error":
            raise OSError("the archive is busy")
        if refusal == "partial":
            Path(output_file).write_bytes(b"partial")
            return
        side = round(2 * float(radius.to_value("deg")) / PIXEL_DEG) + (40 if refusal == "oversize" else 0)
        self.image(filter_name, int(id), ra, dec, side).writeto(output_file, output_verify="ignore")

    @staticmethod
    def image(filter_name: str, tile: int, ra: float, dec: float, side: int) -> fits.PrimaryHDU:
        """A cutout of a tile's gnomonic image, whose pixel values follow the tile's own pixel grid."""
        ra0, dec0 = (math.radians(value) for value in _tile_center(tile))
        a, d = math.radians(ra), math.radians(dec)
        depth = math.sin(dec0) * math.sin(d) + math.cos(dec0) * math.cos(d) * math.cos(a - ra0)
        xi = math.cos(d) * math.sin(a - ra0) / depth
        eta = (math.cos(dec0) * math.sin(d) - math.sin(dec0) * math.cos(d) * math.cos(a - ra0)) / depth
        x = -math.degrees(xi) / PIXEL_DEG + 10_000 + GRID_SHIFT[filter_name]
        y = math.degrees(eta) / PIXEL_DEG + 10_000 - GRID_SHIFT[filter_name]
        x0, y0 = round(x) - side // 2, round(y) - side // 2
        columns, rows = np.arange(x0, x0 + side) % 97, np.arange(y0, y0 + side) % 89
        pixels = (columns[None, :] + 100.0 * rows[:, None]).astype(np.float32) / 1000.0
        header = fits.Header({
            "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CUNIT1": "deg", "CUNIT2": "deg",
            "CRVAL1": _tile_center(tile)[0], "CRVAL2": _tile_center(tile)[1],
            "CRPIX1": 10_000.0 + GRID_SHIFT[filter_name] - x0 + 1,
            "CRPIX2": 10_000.0 - GRID_SHIFT[filter_name] - y0 + 1,
            "CD1_1": -PIXEL_DEG, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": PIXEL_DEG,
            "MAGZERO": 24.5, "FILTER": filter_name,
        })
        return fits.PrimaryHDU(pixels, header)


class Runs:
    """Runs the script in one data folder and records what each run does."""

    def __init__(self, root: Path, archive: FakeArchive, *, exact: bool = False) -> None:
        self.root, self.archive, self._exact = root, archive, exact
        self.records: list[dict[str, Any]] = []
        self._files: dict[str, Any] = {}

    def run(self, *argv: str) -> None:
        events = self.root / "events"
        events.unlink(missing_ok=True)
        self.archive.queries.clear()
        self.archive.requests.clear()
        printed = io.StringIO()
        record: dict[str, Any] = {"argv": self._text(list(argv))}
        with mock.patch.object(sys, "argv", ["script", *argv]), \
                mock.patch.dict(os.environ, {"EUCLID_POLISH_EVENTS_PATH": str(events)}), \
                contextlib.redirect_stdout(printed), contextlib.redirect_stderr(io.StringIO()):
            try:
                record["exit"] = script.main()
            except (ValueError, RuntimeError, OSError) as exc:
                record["error"] = self._text(f"{type(exc).__name__}: {exc}")
        record["printed"] = self._text(printed.getvalue()).splitlines()
        record["events"] = self._events(events)
        record["requests"] = sorted(self.archive.requests.values())
        record["queries"] = sorted({re.sub(r"-?\d+\.\d{10}", "#", query) for query in self.archive.queries})
        files = {str(path.relative_to(self.root)): self._file(path)
                 for path in sorted(self.root.rglob("*")) if path.is_file() and path != events}
        record["files"] = {name: "unchanged" if self._files.get(name) == content else content
                           for name, content in files.items()}
        self._files = files
        self.records.append(record)

    def _text(self, value: Any) -> Any:
        """``value`` with the data folder and the running time left out."""
        text = json.dumps(value).replace(str(self.root.resolve()), "<data>").replace(str(self.root), "<data>")
        text = re.sub(r"RUNTIME_SECONDS=[\d.]+", "RUNTIME_SECONDS=#", text)
        text = re.sub(r'[^ "]*/archive_parent_(\d+)_\w+/', r"<temporary \1>/", text)
        if not self._exact:
            text = re.sub(r"\b[0-9a-f]{64}\b", "<sha256>", text)
        return json.loads(re.sub(r"\([\d.]+ min total\)", "(# min total)", text))

    def _events(self, path: Path) -> list[dict[str, Any]]:
        """The steps and messages of every stage, sorted, since downloads may finish in any order."""
        stages: list[dict[str, Any]] = [{"stage": None, "steps": [], "messages": []}]
        for line in path.read_text().splitlines() if path.exists() else []:
            event = json.loads(line)
            kind, value = event["kind"], event["value"]
            if kind == "stage":
                stages.append({"stage": value, "steps": [], "messages": []})
            elif kind == "step":
                stages[-1]["steps"].append([value["current"], value["total"], value["label"]])
            else:
                stages[-1]["messages"].append(f"{kind}: {self._text(value)}")
        for stage in stages:
            if stage["steps"]:
                stage["steps"] = [sorted(column) for column in zip(*stage["steps"], strict=True)]
                stage["steps"][1] = sorted(set(stage["steps"][1]))
            stage["messages"].sort()
        return stages

    def _number(self, value: float) -> float:
        # The last digits of sines and cosines differ between computers.
        return value if self._exact or not math.isfinite(value) else float(f"{value:.8g}")

    def _value(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: self._value(item) for key, item in value.items() if key not in (
                {"created_at"} if self._exact else {
                    "created_at", "stars_csv_sha256", "header_sha256", "bundle_sha256", "plan_fingerprint",
                    "source_plan_fingerprint", "collection_fingerprint", "manifest_sha256",
                    "source_manifest_sha256", "fov"})}
        if isinstance(value, list):
            return [self._value(item) for item in value]
        if isinstance(value, float):
            return self._number(value)
        return self._text(value) if isinstance(value, str) else value

    def _file(self, path: Path) -> Any:
        if path.suffix == ".fits":
            with fits.open(path) as hdul:
                return [[hashlib.md5(b"" if hdu.data is None else hdu.data.tobytes()).hexdigest()[:12],
                         self._digest([[card.keyword, self._value(card.value), card.comment]
                                       for card in hdu.header.cards
                                       if self._exact or card.keyword not in
                                       ("CHECKSUM", "DATASUM", "PLANHASH", "SRCPLAN")])]
                        for hdu in hdul] if hdul else []
        if path.suffix == ".json" and path.stat().st_size > 1:
            payload = self._value(json.loads(path.read_text()))
            samples = payload.pop("samples", None)
            if samples is not None and len(samples) > 10:
                payload["samples digest"] = self._digest(samples)
                samples = [samples[0], samples[-1]]
            return {**payload, "samples": samples}
        if path.suffix == ".csv":
            return [",".join(str(self._number(float(cell))) if re.fullmatch(r"-?\d+\.\d+", cell) else cell
                             for cell in line.split(",")) for line in path.read_text().splitlines()]
        return path.stat().st_size

    @staticmethod
    def _digest(value: Any) -> str:
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


def single_disk(runs: Runs) -> None:
    """Four-band cutouts at random positions: two fail, one is there already in the next run."""
    common = ("--n-positions", "6", "--radius-deg", "0.6", "--vis-pixels", "32", "--workers", "2")
    runs.run(*common, "--dry-run")
    runs.archive.refuse = lambda band, ra, dec, _try: "error" if band == "NIR_J" and dec > 66.1 else None
    runs.run(*common)
    runs.archive.refuse = lambda *_: None
    runs.run(*common, "--seed", "7")
    runs.run(*common, "--regenerate-catalog", "--seed", "7", "--output-dir", str(runs.root / "other"))
    runs.run("--n-positions", "2", "--dec-centre", "-30", "--vis-pixels", "32",
             "--output-dir", str(runs.root / "outside"))


def _write_stars(path: Path) -> None:
    rng = np.random.default_rng(11)
    rows = ["id,ra,dec,magnitude", "900,10.0,10.0,18", "901,nan,1.0,18", "902,bad,1.0,18"]
    for field, (ra, dec) in enumerate([(269.7, 66.0), (61.2, -48.4), (52.9, -28.1)]):
        for star in range(60 - 15 * field):
            rows.append(f"{100 * field + star},{ra + rng.normal(0, 1.2):.6f},"
                        f"{dec + rng.normal(0, 0.8):.6f},18")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([*rows, rows[4]]) + "\n")


def star_support(runs: Runs) -> None:
    """One VIS field per parent mosaic around clusters of stars, with bad downloads and changed inputs."""
    stars = runs.root / "euclid_stars" / "stars.csv"
    _write_stars(stars)
    out = runs.root / "euclid_sky" / "vis_noise_samples"
    common = ("--sampling-mode", "star-support", "--n-clusters", "7", "--vis-pixels", "64",
              "--star-support-csv", str(stars), "--candidates-per-sample", "6")

    def unreliable(_band: str, _ra: float, dec: float, attempt: int) -> str | None:
        if dec < -47.5:
            return "error" if attempt % 2 else "partial"
        if dec < 0:
            return "oversize"
        return "error" if attempt < 3 else None

    runs.run(*common, "--dry-run")
    runs.archive.refuse = unreliable
    runs.run(*common)
    runs.archive.refuse = lambda *_: None
    runs.run(*common, "--dry-run")
    (out / "cutouts" / "sky_0001.fits").write_bytes(b"damaged")
    runs.run(*common, "--workers", "3")
    runs.run(*common)
    runs.run(*common, "--seed", "3")
    runs.run(*common, "--source-release", " ")
    manifest = out / "vis_noise_sampling_manifest.json"
    payload = json.loads(manifest.read_text())
    manifest.write_text(json.dumps({**payload, "version": 2}))
    runs.run(*common)
    runs.run(*common, "--regenerate-catalog", "--samples-per-cluster", "2", "--seed", "3")
    runs.run(*common, "--n-clusters", "2", "--regenerate-catalog")


def _source_manifest(runs: Runs) -> Path:
    """44 finished VIS samples. Only the first four have an image; the third has no NISP mosaic
    around it, and the image of the fourth names another parent."""
    root = runs.root / "euclid_sky" / "vis_noise_samples"
    (root / "cutouts").mkdir(parents=True)
    plan = {"source_release": "Q1_R1", "cutout_size_vis_pixels": SOURCE_PIXELS, "seed": 42}
    samples = []
    for index in range(44):
        tile = 10_000 * 312 + 201 + 2 * index
        ra, dec = _tile_center(tile)
        row = {**runs.archive._row(tile, "VIS"), "parent_id": f"vis-{index:02d}"}
        samples.append({"sample_id": index, "anchor_id": f"EDF-N-{index:03d}", "slot": 0, "field": "EDF-N",
                        "parent_id": f"vis-{index:02d}", "parent": row, "ra": ra, "dec": dec,
                        "status": "written", "output_path": f"/remote/cutouts/sky_{index:04d}.fits"})
        if index < 4:
            image = runs.archive.image("VIS", tile, ra, dec, SOURCE_PIXELS)
            primary = fits.PrimaryHDU(header=fits.Header({
                "POS_ID": index, "PARENT": "other" if index == 3 else f"vis-{index:02d}",
                "RELEASE": "Q1_R1", "RA": ra, "DEC": dec}))
            fits.HDUList([primary, fits.ImageHDU(image.data, image.header, name="VIS")]).writeto(
                root / "cutouts" / f"sky_{index:04d}.fits")
    path = root / "vis_noise_sampling_manifest.json"
    encoded = json.dumps(plan, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()
    path.write_text(json.dumps({"version": 1, "kind": "euclid_vis_noise_sampling", "source_release": "Q1_R1",
                                "plan": plan, "plan_fingerprint": hashlib.sha256(encoded).hexdigest(),
                                "samples": samples}))
    return path


def archive_fields(runs: Runs) -> None:
    """Matched four-band fields: one parent is complete, others fail, and a later run finishes a second."""
    common = ("--sampling-mode", "archive-fields", "--vis-pixels", "256")
    runs.run(*common, "--dry-run")
    source = _source_manifest(runs)
    out = runs.root / "euclid_sky" / "archive_fields"
    runs.run(*common, "--dry-run")
    second = json.loads(source.read_text())["samples"][1]["ra"]
    runs.archive.refuse = lambda band, ra, _dec, attempt: (
        "partial" if band == "NIR_H" and (abs(ra - second) < 1e-3 or attempt < 2) else None)
    runs.run(*common)
    runs.archive.refuse = lambda *_: None
    (out / "cutouts" / "field_0003.fits").write_bytes(b"damaged")
    runs.run(*common, "--workers", "3")
    runs.archive.refuse = lambda band, *_: "error" if band == "NIR_Y" else None
    runs.run(*common, "--force-redownload")
    runs.archive.refuse = lambda *_: None
    runs.run(*common)
    runs.run(*common, "--source-release", "DR1")
    manifest = out / Config.EuclidSky.ARCHIVE_FIELDS_MANIFEST_FILENAME
    manifest.write_text(manifest.read_text().replace('"kind": "euclid_archive_fields"', '"kind": "other"'))
    runs.run(*common)
    manifest.write_text("{")
    runs.run(*common)
    source.write_text(source.read_text().replace('"status": "written"', '"status": "failed"', 1))
    runs.run(*common)


def refusals(runs: Runs) -> None:
    runs.run("--force-redownload")
    runs.run("--n-positions", "2", "--dec-centre", "90", "--dry-run")


SCENARIOS = (single_disk, star_support, archive_fields, refusals)


@contextlib.contextmanager
def _stand_ins(root: Path) -> Iterator[FakeArchive]:
    archive = FakeArchive()
    with mock.patch.object(archives, "euclid", lambda: archive), mock.patch.object(time, "sleep"), \
            mock.patch.object(_ValidHDU, "_get_timestamp", lambda _self: "2026-01-01T00:00:00"), \
            mock.patch.object(Config, "EUCLID_SKY_DIR", str(root / "euclid_sky")), \
            mock.patch.object(Config, "EUCLID_ARCHIVE_FIELDS_DIR", str(root / "euclid_sky/archive_fields")):
        yield archive


def record(scenario: Callable[[Runs], None], root: Path, *, exact: bool = False) -> list[dict[str, Any]]:
    """Every run of one scenario in the empty folder ``root``."""
    with _stand_ins(root) as archive:
        runs = Runs(root, archive, exact=exact)
        scenario(runs)
    return json.loads(json.dumps(runs.records))


def main() -> None:
    payload = {}
    for scenario in SCENARIOS:
        with tempfile.TemporaryDirectory() as root:
            payload[scenario.__name__] = record(scenario, Path(root))
    REFERENCE.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {REFERENCE}")


if __name__ == "__main__":
    main()
