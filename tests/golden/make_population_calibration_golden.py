"""Golden run of the population calibration: queries, fits, page payloads and figures of both releases.

The console pages run every step, as a user does: count queries, the 24-cone census, the galaxy and star
fits, the plot data and the figures. :mod:`tests.golden.fake_euclid_archive` answers the queries.

Rewrite the reference with ``python -m tests.golden.make_population_calibration_golden``, and only when a
change is intended.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import os
import re
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from PIL import Image as Picture

os.environ.setdefault("EUCLID_POLISH_DISABLE_AUTO_SSH", "1")

from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish.image.tfio import write_images
from euclid_polish.population.distributions.corner import build_galaxy_corner
from euclid_polish.sky.observation import calibration_release
from euclid_polish.web import euclid_session, job_config
from euclid_polish.web.app import create_app
from euclid_polish.web.helpers.paths import _sky_records_local_dir
from euclid_polish.web.jobs import REGISTRY
from tests.golden.fake_euclid_archive import FakeArchives
from tests.golden.store import environment

REFERENCE = Path(__file__).with_name("population_calibration.json")
RELEASES = ("q1", "dr1")
_JOB_LIMIT_S = 600.0
_SIDE = 128
#: Draws of the galaxy model in the corner plot; the page takes 6000, which needs minutes.
_CORNER_DRAWS = 300
#: Values that differ between two runs of the same code: times, folders, and digests and sizes that
#: contain them.
_VOLATILE = re.compile(r"(_at|path|mtime|mtime_ns|_cache|elapsed|size_bytes|input_fingerprint)$|^size$")


class _Session:
    """A logged-in archive session."""

    def relogin(self) -> bool:
        return True


def write_generated_fields(folder: Path) -> None:
    """Two splits of small generated fields: the source lists, and the clean images of the test split."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(5)
    for split in ("test", "train"):
        rows, scenes = [], []
        for field in range(2):
            y, x = np.indices((_SIDE, _SIDE))
            scene = np.zeros((_SIDE, _SIDE, 4), np.float32)
            for index in range(14):
                kind = ("galaxy", "galaxy", "star", "lens")[index % 4]
                px, py = rng.uniform(16, _SIDE - 16, 2)
                flux, radius = float(10 ** rng.uniform(2.5, 4.5)), float(rng.uniform(0.1, 0.5))
                sigma = radius / 0.05 / 1.1774
                light = np.exp(-0.5 * ((x - px) ** 2 + (y - py) ** 2) / sigma**2) / (2 * np.pi * sigma**2)
                scene += (flux * light)[..., None] * np.array([1.0, 0.8, 0.7, 0.6], np.float32)
                row = {"field_index": field, "type": kind, "render": "tng", "x_pix": px, "y_pix": py,
                       "off_field": index == 13, "re_arcsec": radius, "flux_vis_e": flux}
                row |= {"flux_y_e": flux * 0.8, "flux_j_e": flux * 0.7, "flux_h_e": flux * 0.6}
                for number, name in enumerate(("mag_vis", "mag_y_e", "mag_j_e", "mag_h_e")):
                    row[name] = 24.0 - 1.1 * np.log(flux / 1e3) - 0.3 * number
                if split == "test":
                    row["achieved_vis_2fwhm_mag"] = row["mag_vis"] + 0.3
                    row |= {"vis_minus_y_mag": 0.4 + 0.1 * index, "y_j_color_mag": 0.2, "j_h_color_mag": 0.1}
                rows.append(row)
            scenes.append(Image(scene, 0.05, Config.LR_INPUT_BAND_NAMES, True))
        with (folder / f"sources_{split}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if split == "test":
            write_images(scenes, "clean_test", records_dir=str(folder))
            write_images(scenes, "dirty_test", records_dir=str(folder))


@contextlib.contextmanager
def _console(folder: Path, release: str) -> Iterator[Any]:
    """A client of the console whose files are all in ``folder``."""
    cosmos = folder / "population_comparison" / "cosmos2025"
    with (mock.patch.object(Config, "DATA_DIR", str(folder)),
          mock.patch.object(Config, "FASRC_CACHE_DIR", str(folder / "fasrc")),
          mock.patch.object(Config, "COSMOS_POPULATION_PRIOR_PATH", str(cosmos / "prior.npz")),
          mock.patch.object(Config, "JOINT_GALAXY_POPULATION_FIT_PATH", str(cosmos / "fit.json")),
          mock.patch.object(job_config, "CONFIG_PATH", str(folder / "job_config.json")),
          mock.patch.object(job_config, "CONFIG_DIR", str(folder)),
          mock.patch.object(euclid_session, "_catalog", _Session()),
          mock.patch.dict(build_galaxy_corner.__kwdefaults__, model_draws=_CORNER_DRAWS),
          mock.patch.dict(os.environ, {calibration_release.RELEASE_ENV: release})):
        write_generated_fields(Path(_sky_records_local_dir()))
        yield create_app().test_client()


def _run_job(client: Any, address: str) -> Any:
    """Start the job behind ``address``, wait for it and return its result."""
    response = client.post(address)
    if response.status_code != 200:
        raise AssertionError(f"{address}: {response.status_code} {response.get_json()}")
    job = REGISTRY.get(response.get_json()["job_id"])
    if job is None:
        raise AssertionError(f"{address}: the job is gone")
    deadline = time.monotonic() + _JOB_LIMIT_S
    while job.status == "running":
        if time.monotonic() > deadline:
            raise AssertionError(f"{address} did not finish")
        time.sleep(0.05)
    if job.status != "done":
        raise AssertionError(f"{address}: {job.status}\n{job.error}")
    return job.result


def _saved_cones(release: str) -> dict[str, Any]:
    cones = [{"ra": 260.0 + 2.0 * index, "dec": 64.0 - index, "star_id": str(index)} for index in range(4)]
    return {"cones": cones, "radius_arcmin": 5.0, "selection_seed": 7, "release": release}


def _file(path: Path) -> Any:
    """The content of an artifact: parsed JSON, or the rows of a table."""
    if path.suffix == ".json":
        return json.loads(path.read_text())
    if path.suffix == ".npz":
        with np.load(path) as arrays:
            return {name: arrays[name].tolist() for name in arrays.files}
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


def record(release: str, folder: Path) -> dict[str, Any]:
    """Run the whole calibration of ``release`` in an empty ``folder``; return its outcome by name."""
    archives = FakeArchives(esa_color_queries_fail=release == "dr1")
    outcome: dict[str, Any] = {}
    with archives.installed(), _console(folder, release) as client:
        population = calibration_release.population_dir()
        population.mkdir(parents=True)
        (population / "euclid_population_meta.json").write_text(json.dumps(_saved_cones(release)))
        outcome["empty page"] = client.get("/api/galaxy-distributions").get_json()
        for name, address in (
            ("census", "/api/galaxy-distributions/refresh-population-cones"),
            ("galaxy queries", "/api/galaxy-distributions/query-q1-counts"),
            ("star queries", "/api/star-distribution/query"),
            ("star fit", "/api/star-distribution/fit"),
            ("galaxy activation", "/api/galaxy-distributions/activate"),
            ("star activation", "/api/star-distribution/activate"),
            ("galaxy fit", "/api/galaxy-distributions/fit"),
        ):
            outcome[name] = _run_job(client, address)
        for address in (
            "/api/galaxy-distributions", "/api/galaxy-distributions?include_training=1",
            "/api/galaxy-distributions/joint-pair?x=magnitude&y=log_radius",
            "/api/star-distribution", "/api/star-distribution?include_training=1",
            "/api/population-comparison",
        ):
            response = client.get(address)
            outcome[address] = {"status": response.status_code, "payload": response.get_json()}
        for name in ("galaxy-distribution-plate", "population-atlas", "star-population-calibration"):
            response = client.get(f"/view/{name}?dpi=120")
            if response.status_code != 200:
                raise AssertionError(f"{name}: {response.get_json()}")
            outcome[f"{name} pixels"] = np.asarray(Picture.open(io.BytesIO(response.data)).convert("RGB"))
        for path in sorted(population.rglob("*")):
            if path.suffix in {".json", ".csv", ".npz"}:
                outcome[f"file {path.relative_to(population)}"] = _file(path)
    outcome["queries"] = archives.queries
    return outcome


def _without_volatile(value: Any, folder: str) -> Any:
    if isinstance(value, dict):
        return {key: _without_volatile(item, folder) for key, item in value.items()
                if not _VOLATILE.search(str(key))}
    if isinstance(value, list):
        return [_without_volatile(item, folder) for item in value]
    if isinstance(value, np.ndarray):
        return hashlib.sha256(value.tobytes()).hexdigest()
    return value.replace(folder, "<folder>") if isinstance(value, str) else value


def _rounded_query(query: str) -> str:
    """The query with its numbers rounded, because the last digit of a flux limit depends on the platform."""
    return re.sub(r"\d+\.\d{8,}(?:e[+-]\d+)?", lambda match: f"{float(match[0]):.10g}", query)


def _numbers(value: Any) -> Iterator[float]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _numbers(item)
    elif isinstance(value, list):
        for item in value:
            yield from _numbers(item)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield float(value)


def _summary(value: Any) -> dict[str, Any]:
    """Facts that another platform reproduces: the names, the count and the size of the numbers."""
    numbers = np.fromiter(_numbers(value), np.float64)
    numbers = numbers[np.abs(numbers) < 1e12]           # leaves object ids and digests out
    facts: dict[str, Any] = {"numbers": int(numbers.size)}
    if numbers.size:
        facts["sum"] = float(f"{np.sum(numbers):.7g}")
        facts["absolute_sum"] = float(f"{np.sum(np.abs(numbers)):.7g}")
    if isinstance(value, dict):
        facts["keys"] = sorted(value)
    return facts


def describe(outcome: dict[str, Any], folder: Path) -> dict[str, Any]:
    """What the reference keeps of :func:`record`: digests for this platform, summaries for every platform."""
    queries = [_rounded_query(query) for query in outcome["queries"]]
    kinds = {re.sub(r"[\d.+-]+", "#", query): query for query in reversed(queries)}
    plain = _without_volatile({key: value for key, value in outcome.items() if key != "queries"},
                              os.path.realpath(folder))
    return {
        "queries": {
            "count": len(queries),
            "sha256": hashlib.sha256("\n".join(queries).encode()).hexdigest(),
            "first_of_each_kind": list(kinds.values()),
        },
        "sha256": {key: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
                   for key, value in plain.items()},
        "summary": {key: _summary(value) for key, value in plain.items() if not key.endswith("pixels")},
    }


def main() -> None:
    """Rewrite the reference file."""
    document: dict[str, Any] = {"environment": environment(), "releases": {}}
    for release in RELEASES:
        with tempfile.TemporaryDirectory() as parent:
            folder = Path(os.path.realpath(parent)) / "data"
            document["releases"][release] = describe(record(release, folder), folder)
    REFERENCE.write_text(json.dumps(document, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    print(f"wrote {REFERENCE}")


if __name__ == "__main__":
    main()
