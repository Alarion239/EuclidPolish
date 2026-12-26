"""Whole dialogues of the interactive menu: scripted answers -> questions, choices, defaults and printed text.

Archive, models, simulators and figures are stand-ins, so no dialogue contacts a service or trains.

Rewrite the reference with ``python -m tests.golden.make_cli_dialogues_golden``, and only when a change of the
dialogues is intended.
"""

from __future__ import annotations

import builtins
import contextlib
import getpass
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
from astropy.io import fits

from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish.image.tfio import open_writer
from euclid_polish.psf import PSF
from euclid_polish.sky.generation.source_catalog import SourceCatalogWriter
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.catalog import CatalogObject, EuclidAuthError
from euclid_polish_lab.cli import main as cli_main
from euclid_polish_lab.psf.psf_extractor import PSFExtractor
from euclid_polish_lab.training.log_plot import default_log_path
from tests._production_fixtures import FakeProductionModel

REFERENCE = Path(__file__).with_name("cli_dialogues.json")
BANDS = Config.LR_INPUT_BAND_NAMES
STARS = "./data/euclid_stars"


class _Ask:
    def __init__(self, answer: Any) -> None:
        self._answer = answer

    def ask(self) -> Any:
        return self._answer


class Dialogue:
    """The scripted answers, and everything the program says in order."""

    def __init__(self, answers: list[Any]) -> None:
        self._answers = list(answers)
        self.said = io.StringIO()

    def _next(self, question: str) -> Any:
        if not self._answers:
            raise AssertionError(f"no answer left for {question!r}")
        answer = self._answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def finish(self) -> None:
        if self._answers:
            raise AssertionError(f"unused answers: {self._answers}")

    def input(self, prompt: str = "") -> str:
        print(f"[input] {prompt}")
        return self._next(prompt)

    def password(self, prompt: str = "") -> str:
        print(f"[password] {prompt}")
        return self._next(prompt)

    def confirm(self, message: str, default: bool = True, **_: Any) -> _Ask:
        print(f"[confirm default={default}] {message}")
        return _Ask(self._next(message))

    def select(self, message: str, choices: Any = (), **_: Any) -> _Ask:
        print(f"[select] {message}")
        self._print_choices(choices)
        answer = self._next(message)
        # A menu returns only what it lists; a custom folder may also stand for the listed default.
        if isinstance(answer, bool) or (message.endswith("Select an action:") and answer is not None
                                        and answer not in [choice["value"] for choice in choices]):
            raise AssertionError(f"{message!r} does not offer {answer!r}")
        return _Ask(answer)

    def checkbox(self, message: str, choices: Any = (), **_: Any) -> _Ask:
        print(f"[checkbox] {message}")
        self._print_choices(choices)
        return _Ask(self._next(message))

    @staticmethod
    def _print_choices(choices: Any) -> None:
        for choice in choices:
            print(f"  ({choice['value']}{', checked' if choice.get('checked') else ''}) {choice['name']}")


@dataclass
class Case:
    """One dialogue: the answers in order, the files it starts from, and stand-ins by name."""

    answers: list[Any]
    files: Callable[[], None] | None = None
    fakes: dict[str, Any] = field(default_factory=dict)


# --- files -------------------------------------------------------------------------------------------------

def _catalog(ids: tuple[int, ...] = (1, 2), magnitude: float | None = 18.25) -> None:
    CatalogObject.write([CatalogObject(ra=150.0 + i * 0.01, dec=2.0, id=i, magnitude=magnitude) for i in ids],
                        os.path.join(STARS, Config.CATALOG_FILE))


def _cutout(star: int, band: str = "VIS", broken: bool = False) -> None:
    path = Path(Config.cutout_dir_for_band(band, root=os.path.join(STARS, Config.CUTOUTS_SUBDIR)))
    path.mkdir(parents=True, exist_ok=True)
    path /= f"star_{star:04d}_64.fits"
    if broken:
        path.write_bytes(b"not a FITS file")
    else:
        fits.PrimaryHDU(np.arange(256, dtype=np.float32).reshape(16, 16) + 1).writeto(path)


def _image(index: int, side: int, value: float, *, clean: bool) -> Image:
    scale = Config.DEFAULT_PIXEL_SCALE if clean else Config.BAND_VIS.pixel_scale_lr_arcsec
    return Image(data=np.full((side, side, 4), value, np.float32), pixel_scale_arcsec=scale, band_names=BANDS,
                 is_clean=clean, index=index)


def _records(*names: str, n: int = 2) -> None:
    for name in names:
        clean = not name.startswith("dirty")
        with open_writer(name, records_dir=Config.RECORDS_DIR_V2) as writer:
            for i in range(n):
                writer.write(_image(i, 8 if clean else 4, 6.0 + i, clean=clean), index=i)


def _clean_records_with_stars() -> None:
    _records("clean_train", "clean_test")
    with SourceCatalogWriter(os.path.join(Config.RECORDS_DIR_V2, "sources_test.csv")) as sources:
        sources.add_field(1, {"stars": [{"type": "star", "x_pix": 3.0, "y_pix": 4.0, "mag_vis": 18.0,
                                         "mag_y_e": 18.0, "mag_j_e": 18.0, "mag_h_e": 18.0}]})


def _psf(name: str = Config.get_band("VIS").psf_fits_filename) -> None:
    yy, xx = np.mgrid[-7:8, -7:8]
    kernel = np.exp(-(xx ** 2 + yy ** 2) / 8.0).astype(np.float32)
    PSF(kernel, pixel_scale=0.05, oversampling=2).save("./data/euclid_psf", filename=name)


def _file(path: str) -> Callable[[], None]:
    def write() -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"x")
    return write


def _lr_file() -> None:
    np.save("lr.npy", np.ones((4, 4, 4), np.float32))
    np.save("hr.npy", np.ones((8, 8), np.float32))


def _models() -> None:
    base = Path(ensemble_registry.default_ensemble_dir())
    for name, steps in (("member_02", (5,)), ("member_10", (6, 7)), ("member_11", ())):
        folder = base / name
        folder.mkdir(parents=True)
        (folder / "origin.json").write_text("{}")
        for step in steps:
            (folder / f"ckpt-{step}.index").write_bytes(b"")
        if steps:
            (folder / "checkpoint").write_text(
                f'model_checkpoint_path: "ckpt-{steps[-1]}"\n'
                + "".join(f'all_model_checkpoint_paths: "ckpt-{step}"\n' for step in steps))
    Path(default_log_path(str(base / "member_10"))).write_text("step\n")


def _all(*writers: Callable[[], None]) -> Callable[[], None]:
    def write() -> None:
        for writer in writers:
            writer()
    return write


# --- stand-ins ---------------------------------------------------------------------------------------------

class FakeCatalog:
    """The Euclid archive: two stars around the query position, one download result per band."""

    user: str | None = None

    def __init__(self, login: str | None = None, password: str | None = None) -> None:
        if login == "wrong":
            raise EuclidAuthError("login failed for wrong")
        self.user = login or "from_environment"

    @classmethod
    def anonymous(cls) -> FakeCatalog:
        client = cls()
        client.user = None
        return client

    def query_bright_stars(self, number: int, **cuts: Any) -> list[CatalogObject]:
        print(f"<query {number} as {self.user}: {sorted(cuts.items())}>")
        if cuts.get("dec") == 65.0:
            raise RuntimeError("archive is down")
        return [CatalogObject(ra=150.0 + i * 0.01, dec=2.0, magnitude=17.0 + i) for i in (1, 2, 3)]

    def download_cutouts(self, objects: list[CatalogObject], output_dir: str, config: Any,
                         show_progress: bool = False) -> dict[str, Any]:
        print(f"<download {len(objects)} stars of {config.band}, {config.max_workers} workers, to {output_dir}>")
        if config.band == "H_E":
            raise RuntimeError("no connection")
        troubles = {"rejected_ids": [1], "unmatched_ids": [2], "invalid_coordinate_ids": [3], "failed": 1,
                    "error": "mosaic lookup failed"} if config.band == "Y_E" else {}
        return {"downloaded": 2, "valid": 2, "corrupted": 0, **troubles}


class FakeExtractor(PSFExtractor):
    """Finds two cutouts and returns a PSF of one pixel."""

    def get_cutout_files(self, cutout_dir: str, cutout_size: int | None = None) -> list[str]:
        return [] if cutout_size == 32 else [f"star_000{i}_{cutout_size}.fits" for i in (1, 2)]

    def build_epsf(self, files: list[str]) -> Any:
        print(f"<build ePSF from {files}, {self.config}>")
        if len(files) == 1:
            raise RuntimeError("too few stars")
        return None, None

    def to_psf(self, pixel_scale: float) -> Any:
        def save(folder: str, filename: str) -> str:
            return os.path.join(folder, filename)
        return SimpleNamespace(save=save)

    def get_summary(self) -> dict[str, Any]:
        return {"shape": (63, 63), "oversampling": self.config.oversampling, "data_type": "float32"}


class FakeForward:
    """Rebins by two and adds the stars to the target; refuses the second field of the training split."""

    def __init__(self, psf_sets_by_band: Any, config: Any) -> None:
        # The reference is older than this setting; another value than off would show.
        print(f"<forward model {config}>".replace("star_positions='nearest_pixel', ", ""))
        self.config = config

    def process(self, scene: Image, rng: np.random.Generator, *, star_hr_4ch: np.ndarray | None = None,
                star_positions: str = "nearest_pixel", star_points: Any = None) -> Any:
        if scene.index == 1 and star_hr_4ch is None:
            raise ValueError("bad field")
        data = scene.data + (0.0 if star_hr_4ch is None else star_hr_4ch)
        lr = data.reshape(4, 2, 4, 2, 4).sum(axis=(1, 3))
        print(f"<observe field {scene.index}, stars: {star_hr_4ch is not None}, draw {rng.random():.6f}>")
        return (Image(data=lr, pixel_scale_arcsec=0.1, band_names=BANDS, is_clean=False),
                Image(data=data, pixel_scale_arcsec=0.05, band_names=BANDS, is_clean=True))


class FakeSky:
    def __init__(self, prior: Any, config: Any) -> None:
        print(f"<simulator {config}>")

    def simulate_field(self, rng: np.random.Generator) -> tuple[Image, dict[str, Any]]:
        print(f"<scene, draw {rng.random():.6f}>")
        return _image(0, 8, 1.0, clean=True), {"stars": []}


class FakeVisualizer:
    def __init__(self, **options: Any) -> None:
        print(f"<figure {options}>")

    def add_scale_panel(self, data: np.ndarray, **options: Any) -> None:
        print(f"<panel {data.shape} {options}>")

    def add_statistics_panel(self, data: np.ndarray, info: dict[str, Any]) -> None:
        print(f"<statistics {info}>")

    def save_figure(self, path: str) -> None:
        print(f"<save {path}>")


def _told(name: str, result: Any = None) -> Callable[..., Any]:
    """A stand-in that prints its call, arrays as their shapes, and returns ``result``."""
    def short(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return f"array{value.shape} of mean {float(value.mean()):.4f}"
        if isinstance(value, Image):
            return f"field {value.index} of mean {float(value.data.mean()):.4f}"
        if isinstance(value, list):
            return [short(item) for item in value]
        if isinstance(value, FakeProductionModel):
            return "the model"
        if isinstance(value, FakeCatalog) or callable(value):
            return type(value).__name__
        return value

    def call(*args: Any, **options: Any) -> Any:
        print(f"<{name} {[short(a) for a in args]} { {k: short(v) for k, v in sorted(options.items())} }>")
        if isinstance(result, BaseException):
            raise result
        return result
    return call


def _run(code: int) -> Any:
    def run(command: list[str], check: bool = True) -> subprocess.CompletedProcess[bytes]:
        print(f"<run {[os.path.basename(part) if part.endswith('.py') else part for part in command[1:]]}>")
        return subprocess.CompletedProcess(command, code)
    return SimpleNamespace(run=run)


def _load_model(base_dir: str, *, log: Callable[[str], None]) -> FakeProductionModel:
    log("loading member_10\n")
    return FakeProductionModel(5.0)


def _psf_sets(psf_dir: str, require_empirical: bool, target_pixel_scale: float) -> dict[str, Any]:
    print(f"<load PSFs of {psf_dir}, strict {require_empirical}, {target_pixel_scale}>")
    if require_empirical:
        raise FileNotFoundError("no PSF of Y_E")
    return {}


#: Stand-ins of every case, by the name under which the menu modules import them.
FAKES: dict[str, Any] = {
    "EuclidCatalog": FakeCatalog,
    "archives": SimpleNamespace(euclid=lambda: SimpleNamespace(logout=lambda: print("<archive logout>"))),
    "PSFExtractor": FakeExtractor,
    "ObservationSimulator": FakeForward,
    "SkySimulator": FakeSky,
    "BaseVisualizer": FakeVisualizer,
    "CosmosTngPrior": lambda path: [0, 1, 2],
    "active_star": lambda: {"stub": True},
    "SkySimulatorConfig": lambda **settings: settings,
    "load_all_band_psf_sets": _psf_sets,
    "load_production_model": _load_model,
    "evaluate_member_on_records": _told("score", {"subset": "test", "n_scored": 2, "psnr_stretched": 41.25}),
    "fetch_and_superresolve": _told("fetch", ("SR.fits", "SR.png")),
    "reconstruct_and_render": _told("render", ["a.png", "b.png"]),
    "plot_reconstruction": _told("plot"),
    "plot_training_log": _told("plot log", (12, 3000)),
    "draw_star_positions": _told("draw stars"),
    "draw_clean_image": _told("draw clean"),
    "draw_dirty_image": _told("draw dirty"),
    "draw_clean_dirty_pair": _told("draw pair"),
    "subprocess": _run(0),
}


# --- the dialogues -----------------------------------------------------------------------------------------

def _menu(module: str, *actions: Any) -> list[Any]:
    """Open one module, do the actions, and go back out of the program."""
    return [module, *actions, "back", "exit"]


_QUERY = ["270", "66", "1", "20", ""]
_BRIGHTEST = ["query_brightest", STARS]

CASES: dict[str, Case] = {
    "exit": Case(["exit"]),
    "escape": Case(["sky", None, "training", None, "visualization", None, "euclid", None, None]),
    "interrupt": Case([KeyboardInterrupt()]),

    "catalog info": Case(_menu("euclid", "info", STARS), _catalog),
    "catalog info without magnitudes": Case(_menu("euclid", "info", "custom", STARS),
                                            lambda: _catalog(magnitude=None)),
    "catalog info without a catalog": Case(_menu("euclid", "info", STARS, False)),
    "catalog info leads to the query": Case(_menu("euclid", "info", STARS, True, STARS, *_QUERY, False)),
    "query": Case(_menu("euclid", "query", STARS, "", "", "", "", "15", True, "query", STARS, *_QUERY, True)),
    "query refuses": Case(_menu(
        "euclid", "query", STARS, "400", "", "", "", "", "query", STARS, "x", "", "", "", "",
        "query", STARS, "270", "95", "", "", "", "query", STARS, "270", "66", "-1", "", "",
        "query", STARS, "270", "66", "1", "many", "", "query", "custom", STARS, "270", "66", "1", "20", "low")),
    "query fails": Case(_menu("euclid", "query", STARS, "270", "65", "", "", "", True)),
    "brightest": Case(_menu("euclid", *_BRIGHTEST, "2", True, "270", "66", "", True, "", True, "15", True, True)),
    "brightest with the defaults": Case(_menu("euclid", "query_brightest", "custom", STARS, "", False, False, False,
                                              True, True)),
    "brightest refuses": Case(_menu(
        "euclid", *_BRIGHTEST, "none", *_BRIGHTEST, "5", True, "400", "66", "1",
        *_BRIGHTEST, "5", True, "270", "x", "1", *_BRIGHTEST, "5", True, "270", "66", "0",
        *_BRIGHTEST, "5", False, True, "faint",
        *_BRIGHTEST, "5", False, False, True, "", *_BRIGHTEST, "5", False, False, False, False, False)),
    "brightest fails": Case(_menu("euclid", *_BRIGHTEST, "5", True, "270", "65", "1", False, False, True, True)),

    "download without a catalog": Case(_menu("euclid", "download", STARS, False)),
    "download": Case(_menu("euclid", "download", STARS, ["VIS", "Y_E"], "64", "3", True), _catalog),
    "download fails": Case(_menu("euclid", "download", "custom", STARS, ["VIS", "H_E"], "", "many", True), _catalog),
    "download stops early": Case(_menu("euclid", "download", STARS, [], "download", STARS, ["VIS"], "", "", False),
                                 _catalog),
    "download of nothing": Case(_menu("euclid", "download", STARS, ["VIS"], "", ""), lambda: _catalog(ids=())),
    "integrity": Case(_menu("euclid", "check", STARS, "info", STARS),
                      lambda: (_catalog(), _cutout(1), _cutout(2, broken=True), _cutout(2, "Y_E", broken=True))),
    "integrity of many": Case(_menu("euclid", "check", "custom", STARS),
                              lambda: [_cutout(i, broken=True) for i in range(1, 13)]),
    "integrity without cutouts": Case(_menu("euclid", "check", STARS)),
    "integrity of an empty folder": Case(_menu("euclid", "check", STARS),
                                         lambda: os.makedirs(f"{STARS}/{Config.CUTOUTS_SUBDIR}")),
    "login": Case(_menu("euclid", "login", "cancel", "login", None, "login", "interactive", "wrong", "secret",
                        "login", "interactive", "someone", "secret", *_BRIGHTEST, "5", False, False, False,
                        True, False, "logout", "login", "env")),

    "psf inventory": Case(_menu("euclid", "psf_inventory", "", "psf_inventory", "elsewhere"), _psf),
    "psf extraction": Case(
        _menu("euclid", "extract_psf", "Y_E", "custom", "cutouts", "./data/euclid_psf", "", "", "", "1024", True,
              "extract_psf", "VIS", "custom", "cutouts", "custom", "psfs", "65", "2", "31", "", True,
              "extract_psf", "VIS", "custom", "cutouts", "./data/euclid_psf", "64", "2", "", "", False,
              "extract_psf", "VIS", "custom", "cutouts", "./data/euclid_psf", "64", "1", "", "", True),
        lambda: os.makedirs("cutouts")),
    "psf extraction refuses": Case(_menu("euclid", *(
        answer for tail in (["many"], ["64", "many"], ["64", "0"], ["64", "", "x"], ["64", "", "30"], ["64", "", "99"],
                            ["64", "", "", "x"], ["64", "", "", "-5"], ["32", "", "", ""])
        for answer in ("extract_psf", "J_E", "custom", "cutouts", "./data/euclid_psf", *tail))),
        lambda: os.makedirs("cutouts")),
    "psf extraction stops early": Case(_menu("euclid", "extract_psf", None, "extract_psf", "H_E", "custom", "nowhere",
                                             "./data/euclid_psf")),

    "generate": Case(_menu("sky", "generate_clean", "cosmos.fits", "2", "1", "0", "", "", True), _file("cosmos.fits")),
    "generate asks": Case(_menu("sky", "generate_clean", "", "generate_clean", "cosmos.fits", "x", "", "", "", "",
                                "generate_clean", "cosmos.fits", "", "", "", "", "100", False,
                                "generate_clean", "cosmos.fits", "1", "1", "1", "0.1", "97", False),
                          _file("cosmos.fits")),
    "generate fails": Case(_menu("sky", "generate_clean", "cosmos.fits", "1", "0", "0", "", "", True),
                           _file("cosmos.fits"), {"active_star": lambda: None}),
    "convolve": Case(_menu("sky", "convolve", "", "n", True), _all(_psf, _clean_records_with_stars)),
    "convolve stops early": Case(_menu("sky", "convolve", "psfs", "", "convolve", "", "no", False),
                                 lambda: _records("clean_validate")),
    "convolve without records": Case(_menu("sky", "convolve", "", "n")),

    "train": Case(_menu("training", "train", "16", "", "1000", "2", "100", True), _all(
        lambda: _records("dirty_train", "hr_train"), _models)),
    "train asks": Case(_menu("training", "train", "x", "", "", "", "", "train", "", "models", "", "", "", False),
                       lambda: _records("dirty_train", "hr_train")),
    "train without records": Case(_menu("training", "train", "", "", "", "", "")),
    "train fails": Case(_menu("training", "train", "", "", "", "", "", True),
                        lambda: _records("dirty_train", "hr_train"), {"subprocess": _run(2)}),
    "train cannot start": Case(_menu("training", "train", "", "", "", "", "", True),
                               lambda: _records("dirty_train", "hr_train"),
                               {"subprocess": SimpleNamespace(run=_told("run", OSError("no such program")))}),
    "train is interrupted": Case(_menu("training", "train", "", "", "", "", "", True),
                                 lambda: _records("dirty_train", "hr_train"),
                                 {"subprocess": SimpleNamespace(run=_told("run", KeyboardInterrupt()))}),
    "train without a score": Case(_menu("training", "train", "", "", "", "", "", True),
                                  lambda: _records("dirty_train", "hr_train"),
                                  {"evaluate_member_on_records": _told("score", ValueError("no checkpoint"))}),
    "evaluate": Case(_menu("training", "evaluate", "", "", "evaluate", "models", "1"),
                     lambda: _records("dirty_test", "hr_test")),
    "evaluate refuses": Case(_menu("training", "evaluate", "", "0", "evaluate", "", "x", "evaluate", "", "")),
    "evaluate fails": Case(_menu("training", "evaluate", "", ""), lambda: _records("dirty_validate", "hr_validate"),
                           {"load_production_model": _told("load", RuntimeError("no production model"))}),
    "inspect": Case(_menu("training", "inspect", "", "inspect", "nowhere"), _models),
    "plot log": Case(_menu("training", "plot_log", "", "", "plot_log", "", "x", "plot_log", "nowhere"), _all(
        _models, lambda: _file(default_log_path(f"{ensemble_registry.default_ensemble_dir()}/member_11"))())),
    "plot log fails": Case(_menu("training", "plot_log", "models", "5"), lambda: _file(default_log_path("models"))(),
                           {"plot_training_log": _told("plot log", ValueError("empty log"))}),

    "reconstruct records": Case(_menu("training", "reconstruct", "tfrecord", "validate", "", ""),
                                lambda: _records("dirty_validate", "hr_validate")),
    "reconstruct records without targets": Case(_menu("training", "reconstruct", "tfrecord", "test", "1", "models"),
                                                lambda: _records("dirty_test", "dirty_train")),
    "reconstruct stops early": Case(_menu("training", "reconstruct", None, "reconstruct", "tfrecord", None,
                                          "reconstruct", "tfrecord", "test", "x", "reconstruct", "file", "",
                                          "reconstruct", "file", "nowhere.npy", "reconstruct", "file", "lr.txt"),
                                    _all(lambda: _records("dirty_test"), _file("lr.txt"))),
    "reconstruct without records": Case(_menu("training", "reconstruct", "tfrecord")),
    "reconstruct empty records": Case(_menu("training", "reconstruct", "tfrecord", "test", ""),
                                      lambda: _records("dirty_test", n=0)),
    "reconstruct file": Case(_menu("training", "reconstruct", "file", "lr.npy", "", "", "",
                                   "reconstruct", "file", "lr.npy", "models", "250", "hr.npy",
                                   "reconstruct", "file", "lr.npy", "", "-3", "nowhere.npy"), _lr_file),
    "reconstruct fails": Case(_menu("training", "reconstruct", "file", "lr.npy", "", "", ""), _lr_file,
                              {"plot_reconstruction": _told("plot", ValueError("bad cube"))}),
    "fetch": Case(_menu("training", "fetch_sr", "10", "-5", "", "", "fetch_sr", "10", "x", "", "models")),
    "fetch fails": Case(_menu("training", "fetch_sr", "10", "-5", "64", ""),
                        fakes={"fetch_and_superresolve": _told("fetch", RuntimeError("no tile"))}),

    "star positions": Case(_menu("visualization", "viz_star_positions", STARS, "viz_star_positions", "custom",
                                 STARS, "viz_star_positions", None), _catalog),
    "star positions without stars": Case(_menu("visualization", "viz_star_positions", "nowhere",
                                               "viz_star_positions", STARS), lambda: _catalog(ids=())),
    "cutouts": Case(_menu("visualization", "viz_cutouts", STARS, "VIS", "", "viz_cutouts", "custom", STARS, "VIS",
                          "2"), lambda: (_catalog(ids=(1, 2, 3)), _cutout(1), _cutout(2, broken=True))),
    "cutouts stop early": Case(_menu("visualization", "viz_cutouts", STARS, None, "viz_cutouts", STARS, "VIS", "x",
                                     "viz_cutouts", "nowhere", "VIS", "", "viz_cutouts", STARS, "VIS", ""),
                               lambda: _catalog(ids=())),
    "psf": Case(_menu("visualization", "viz_psf", "./data/euclid_psf", "VIS", "viz_psf", "custom", "data/euclid_psf",
                      "VIS"), _psf),
    "psf stops early": Case(_menu("visualization", "viz_psf", None, "viz_psf", "nowhere", "viz_psf",
                                  "./data/euclid_psf", None, "viz_psf", "./data/euclid_psf", "H_E"), _psf),
    "training data": Case(_menu("visualization", "viz_training", "clean", "", "", "viz_training", "dirty", "1", "100",
                                "viz_training", "pair", "1", "low"),
                          lambda: _records("clean_train", "clean_test", "dirty_test", "dirty_train", "hr_test")),
    "training data stops early": Case(_menu("visualization", "viz_training", "clean", "x", "viz_training", "clean", "",
                                            "", "viz_training", "dirty", "", "", "viz_training", "pair", "", "",
                                            "viz_training", None, "", "")),
    "training data fails": Case(_menu("visualization", "viz_training", "clean", "", ""),
                                lambda: _records("clean_train"), {"draw_clean_image": _told("draw", ValueError("x"))}),
}


# --- running a dialogue ------------------------------------------------------------------------------------

@contextlib.contextmanager
def _replaced(fakes: dict[str, Any]) -> Iterator[None]:
    """Replace names in every module of the menu that has them."""
    modules = [module for name, module in sorted(sys.modules.items())
               if name.startswith(("euclid_polish.cli", "euclid_polish_lab.cli"))]
    with contextlib.ExitStack() as stack:
        for name, fake in fakes.items():
            holders = [module for module in modules if name in vars(module)]
            if not holders:
                raise AssertionError(f"no menu module uses {name}")
            for module in holders:
                stack.enter_context(mock.patch.object(module, name, fake))
        yield


#: The data folders of the configuration, relative to the working folder. They are read when this module is
#: imported, because the tests move some of them.
_DATA_PATHS = {name: "./data" + value.removeprefix(Config.DATA_DIR) for name, value in vars(Config).items()
               if isinstance(value, str) and value.startswith(Config.DATA_DIR + "/")}


@contextlib.contextmanager
def _data_folders(folder: str) -> Iterator[None]:
    """Work in ``folder``, with every data folder of the configuration inside it."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(contextlib.chdir(folder))
        for name, value in _DATA_PATHS.items():
            stack.enter_context(mock.patch.object(Config, name, value))
        stack.enter_context(mock.patch.object(Config, "DEFAULT_CHECKPOINT_DIR", "./ckpt/wdsr"))
        yield


def transcript(case: Case) -> list[str]:
    """What the program asks and prints in one dialogue, line by line."""
    dialogue = Dialogue(case.answers)
    with (tempfile.TemporaryDirectory() as folder, _data_folders(folder),
          _replaced({**FAKES, "select": dialogue.select, "confirm": dialogue.confirm, "checkbox": dialogue.checkbox,
                     **case.fakes}),
          mock.patch.object(builtins, "input", dialogue.input),
          mock.patch.object(getpass, "getpass", dialogue.password),
          contextlib.redirect_stdout(dialogue.said), contextlib.redirect_stderr(io.StringIO())):
        if case.files is not None:
            case.files()
        # Fixed seeds and a fixed choice of fields, so that the printed seeds and draws repeat.
        with (mock.patch.object(os, "urandom", lambda n: b"\x07" * n),
              mock.patch.object(np.random, "default_rng",
                                lambda seed=1, make=np.random.default_rng: make(seed))):
            try:
                cli_main.main()
            except SystemExit as stop:
                print(f"<exit {stop.code}>")
        dialogue.finish()
        written = sorted(str(path) for path in Path("data").rglob("*") if path.is_file() and "_prov" not in path.parts)
    text = re.sub(re.escape(str(Path(cli_main.__file__).parents[2])), "<repository>", dialogue.said.getvalue())
    text = text.replace(sys.executable, "<python>")
    return [*text.splitlines(), f"files: {written}"]


def record() -> dict[str, list[str]]:
    return {name: transcript(case) for name, case in CASES.items()}


if __name__ == "__main__":
    REFERENCE.write_text(json.dumps(record(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {REFERENCE}")
