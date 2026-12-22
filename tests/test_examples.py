"""The examples run, and the documentation says what the code does.

The python blocks of a page run in order in one namespace, in an empty folder that holds a tiny model and four
archive cutouts under the names that the pages use. ``TrainingRecipe.small`` is replaced by a run of two steps.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import re
import shlex
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, get_args, get_origin, get_type_hints

import numpy as np
import pytest
from astropy.io import fits

import euclid_polish as ep
from euclid_polish.cli import app
from euclid_polish.config import Config
from euclid_polish.instrument import EUCLID
from euclid_polish.settings import DATA_PATHS, VARIABLES, Settings
from euclid_polish.tng.settings import TNGSettings
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish.training.settings import FACTS, Facts
from tests.test_tutorial import interactive_errors

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))
GUIDES = ("README.md", "CONTRIBUTING.md", "CHANGELOG.md", "euclid-polish-lab/README.md")
PAGES = [ROOT / name for name in GUIDES] + sorted(
    path for path in (ROOT / "docs").rglob("*.md") if "superpowers" not in path.parts)


def page(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def blocks(text: str, language: str) -> list[str]:
    """The code blocks of ``language``, also those indented under a list item, without their indent."""
    return [textwrap.dedent(found[2]) for found in re.finditer(rf"^( *)```{language}\n(.*?)^\1```", text, re.S | re.M)]


def commands(text: str) -> list[list[str]]:
    """The shell commands of the ``bash`` blocks, with joined continuation lines and no comments."""
    lines = "\n".join(blocks(text, "bash")).replace("\\\n", " ").splitlines()
    return [words for line in lines if (words := shlex.split(line, comments=True))]


# -- examples ------------------------------------------------------------------ #

def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"example_{name}", ROOT / "examples" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = sys.modules[spec.name] = importlib.util.module_from_spec(spec)  # a dataclass looks itself up
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def anywhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty working folder."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_examples_stay_short(path: Path) -> None:
    assert len(path.read_text().splitlines()) < 60


def test_simulate_custom_instrument(anywhere: Path) -> None:
    load("simulate_custom_instrument").main(["--size", "64"])
    lr, truth = (ep.Image.from_fits(str(anywhere / "camera" / name)) for name in ("lr.fits", "truth.fits"))
    assert lr.shape == (32, 32, 2) and lr.band_names == ("r", "i")
    assert truth.shape == (64, 64, 2) and truth.pixel_scale_arcsec == pytest.approx(0.1)


def test_custom_artifact_changes_nothing_else(anywhere: Path, capsys: pytest.CaptureFixture[str]) -> None:
    example = load("custom_artifact")
    example.main(["--size", "64"])
    assert "VIS: trail of up to" in capsys.readouterr().out
    # What the example claims: the two observations differ by the trail, which is never negative.
    psf = ep.PSFModel.gaussian()
    scene = ep.SersicScenes(size=64).draw(rng=0)
    plain, with_trail = (ep.EuclidForwardModel(psf, extra_artifacts=extra).observe(scene, rng=1).lr.data
                         for extra in ((), [example.SatelliteTrail()]))
    assert (with_trail - plain).max() > 10
    assert (with_trail - plain).min() > -0.01


@pytest.mark.tensorflow
def test_train_small_then_super_resolve(anywhere: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        load("super_resolve").main([])
    assert "run train_small.py first" in capsys.readouterr().err
    load("train_small").main(["--tiny"])
    load("train_small").main(["--tiny", "--resume"])
    load("super_resolve").main(["--size", "64"])
    assert ep.Image.from_fits("sr.fits").shape == (64, 64, 4)


# -- python blocks of the pages ------------------------------------------------ #

#: The pages whose python blocks run here. The tutorial's run in tests/test_tutorial.py.
RUN_HERE = ["README.md", "docs/inference.md", "docs/training.md", "docs/extending.md",
            "docs/forward_model.md", "docs/configuration.md"]

#: The pages whose Python blocks are fragments of a module, such as the hook of a package ``__init__``: they
#: only compile.
FRAGMENTS = ["CONTRIBUTING.md"]


def test_the_python_blocks_of_every_page_run_somewhere() -> None:
    with_python = {path.relative_to(ROOT).as_posix() for path in PAGES
                   if blocks(path.read_text(encoding="utf-8"), "python")}
    assert with_python == {*RUN_HERE, *FRAGMENTS, "docs/tutorial.md"}


def test_readme_blocks_parse_in_the_interactive_interpreter() -> None:
    # A reader pastes these, as the blocks of the tutorial. The guides define classes, which belong in a file.
    assert [interactive_errors(block) for block in blocks(page("README.md"), "python")] == [
        [] for _ in blocks(page("README.md"), "python")]


@pytest.mark.parametrize("name", FRAGMENTS)
def test_python_fragments_compile(name: str) -> None:
    for number, block in enumerate(blocks(page(name), "python")):
        compile(block, f"{name}, python block {number}", "exec")


def test_blocks_finds_an_indented_block() -> None:
    text = "1. Write:\n\n   ```python\n   if x:\n       y()\n   ```\n"
    assert blocks(text, "python") == ["if x:\n    y()\n"]


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    runs, out = tmp_path_factory.mktemp("runs"), tmp_path_factory.mktemp("model")
    rng = np.random.default_rng(0)
    hr = rng.gamma(0.3, 60.0, (3, 32, 32, 4))
    pairs = ep.ArrayPairs(hr.reshape(3, 16, 2, 16, 2, 4).sum(axis=(2, 4)), hr, validation=1, hr_crop=16)
    recipe = TrainingRecipe.small(2).replace(num_res_blocks=1, evaluate_every=1, lr_warmup_steps=0)
    return ep.train(pairs, runs / "run", recipe=recipe).save_pretrained(out)


@pytest.mark.slow
@pytest.mark.tensorflow
@pytest.mark.parametrize("name", RUN_HERE)
def test_python_blocks_run(name: str, anywhere: Path, tiny_model: Path,
                           monkeypatch: pytest.MonkeyPatch) -> None:
    (anywhere / "path" / "to").mkdir(parents=True)
    (anywhere / "path" / "to" / "model").symlink_to(tiny_model)
    for band in ("vis", "y", "j", "h"):
        header = fits.Header({"MAGZERO": 24.0, "CRVAL1": 150.0, "CRVAL2": 2.0, "CRPIX1": 16.5, "CRPIX2": 16.5,
                              "CDELT1": -0.1 / 3600, "CDELT2": 0.1 / 3600,
                              "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN"})
        fits.writeto(anywhere / f"{band}.fits", np.zeros((32, 32), np.float32), header)
    small: Callable[..., TrainingRecipe] = TrainingRecipe.small
    monkeypatch.setattr(TrainingRecipe, "small", lambda steps=2: small(2).replace(
        num_res_blocks=1, evaluate_every=1, lr_warmup_steps=0))
    found = blocks(page(name), "python")
    assert found
    namespace: dict[str, Any] = {}
    for number, code in enumerate(found, 1):
        exec(compile(code, f"{name}, python block {number}", "exec"), namespace)  # noqa: S102


# -- statements of the pages --------------------------------------------------- #

@pytest.mark.parametrize("path", PAGES, ids=lambda path: str(path.relative_to(ROOT)))
def test_relative_links_resolve(path: Path) -> None:
    text = re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.S | re.M)
    targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'src="([^"]+)"', text)
    for target in targets:
        if re.match(r"[a-z]+:", target):
            continue
        file, _, anchor = target.partition("#")
        linked = (path.parent / file).resolve() if file else path
        assert linked.exists(), f"{path.name} links to {target}"
        if anchor:
            headings = re.findall(r"^#+ (.+)$", linked.read_text(encoding="utf-8"), re.M)
            slugs = {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}
            assert anchor in slugs, f"{path.name} links to {target}"


def test_every_page_is_in_the_index() -> None:
    index = page("docs/index.md")
    missing = [path.name for path in (ROOT / "docs").glob("*.md")
               if path.name != "index.md" and f"({path.name})" not in index]
    assert not missing


def test_settings_table_matches_the_recipe() -> None:
    rows = re.findall(r"^\| `(\w+)` \| (\w+) \| `([^`]+)`", page("docs/training.md"), re.M)
    documented = {name: (group, ast.literal_eval(default)) for name, group, default in rows}
    recipe = TrainingRecipe()
    actual = {name: (group, getattr(getattr(recipe, group), name))
              for group, settings in recipe.to_dict().items() for name in settings}
    assert documented == actual


def test_settings_table_says_what_none_stands_for() -> None:
    cells = dict(re.findall(r"^\| `(\w+)` \| \w+ \| `None` \(([^)]*)\)", page("docs/training.md"), re.M))
    numbers = {name: [float(number) for number in re.findall(r"\d+(?:\.\d+)?", cell)]
               for name, cell in cells.items()}
    for name, facts in FACTS.items():
        match facts.stands_for:
            case int() | float() as value:
                assert numbers[name] == [value], name
            case (int() | float(), *_) as values:
                assert numbers[name] == list(values), name
            case ((_, *_), *_) as windows:
                assert numbers[name] == [min(low for _, low, _, _ in windows),
                                         max(high for _, _, high, _ in windows)], name


#: The classes whose fields a science switch of :data:`VARIABLES` names.
SCIENCE_SETTINGS = {"TNGSettings": TNGSettings}


def variables_table() -> str:
    """The table of the environment variables in ``docs/configuration.md``, from the code."""
    fields = {item.name: item for item in dataclasses.fields(Settings)}
    kinds = get_type_hints(Settings)
    rows = ["| Variable | Setting | Type | Default | Meaning |", "|---|---|---|---|---|"]
    for variable in VARIABLES:
        if variable.science is not None:
            owner, name = variable.science.split(".")
            science = {item.name: item for item in dataclasses.fields(SCIENCE_SETTINGS[owner])}[name]
            cells = [f"`{variable.science}`", f"`{science.type}`", f"`{science.default!r}`"]
        elif variable.setting is None:
            cells = ["—", "text", "set in the script"]
        else:
            kind = kinds[variable.setting]
            shown = (" or ".join(f"`{value!r}`" for value in get_args(kind)) if get_origin(kind) is Literal
                     else " or ".join(f"`{part}`" for part in str(fields[variable.setting].type).split(" | ")))
            cells = [f"`{variable.setting}`", shown, f"`{fields[variable.setting].default!r}`"]
        rows.append(f"| `{variable.name}` | {' | '.join(cells)} | {variable.meaning} |")
    return "\n".join(rows)


def data_paths_table() -> str:
    """The table of the data paths in ``docs/configuration.md``, from the code."""
    rows = ["| Data path | `Config` name | Default |", "|---|---|---|"]
    for name, parts in DATA_PATHS.items():
        rows.append(f"| `{name}` | `{name.upper()}` | `<data_dir>/{'/'.join(parts)}` |")
    return "\n".join(rows)


def test_configuration_tables_match_the_settings() -> None:
    text = page("docs/configuration.md")
    assert variables_table() in text
    assert data_paths_table() in text


def test_config_names_the_data_paths_as_the_table_says() -> None:
    settings = Settings(data_dir="/d")
    with pytest.MonkeyPatch.context() as patch:
        for name in DATA_PATHS:
            patch.delattr(Config, name.upper())
        patch.setattr(Config, "DATA_DIR", "/d")
        assert {name: getattr(Config, name.upper()) for name in DATA_PATHS} == {
            name: settings.path(name) for name in DATA_PATHS}


def test_contributing_names_the_facts_of_a_training_setting() -> None:
    (row,) = re.findall(r"^\| a training setting \|.*$", page("CONTRIBUTING.md"), re.M)
    assert "`Facts`" in row
    for name in ("absent", "recorded", "kept", "per_member"):
        assert name in Facts.__dataclass_fields__ and f"`{name}`" in row, name



DOCUMENTED = [(path.name, words) for path in PAGES for words in commands(path.read_text(encoding="utf-8"))]


def test_documented_scripts_exist() -> None:
    # Records of the past may name what is gone.
    current = [path for path in PAGES if path.parent.name != "decisions" and "model_battery" not in path.parts]
    missing = [(path.name, script) for path in current
               for script in re.findall(r"(?<![\w/])(?:scripts|examples|paper_figures)/\w+\.(?:py|sh)\b",
                                        path.read_text(encoding="utf-8"))
               if not (ROOT / script).is_file()]
    assert not missing


#: The programs whose options another file defines: serve.py and ``python -m euclid_polish_lab.web`` only
#: call the console's program.
PROGRAM_FILES = {"scripts/serve.py": "euclid_polish_lab/web/app.py",
                 "euclid_polish_lab.web": "euclid_polish_lab/web/app.py"}


def test_documented_script_options_exist() -> None:
    checked = set()
    for name, words in DOCUMENTED:
        script = next((word for word in words if word.startswith("scripts/") or word in PROGRAM_FILES), None)
        if script is None:
            continue
        source = (ROOT / PROGRAM_FILES.get(script, script)).read_text(encoding="utf-8")
        for option in (word for word in words if word.startswith("--")):
            assert f'"{option}"' in source, f"{name}: {script} has no {option}"
            checked.add((script, option))
    assert {("euclid_polish_lab.web", "--port"), ("euclid_polish_lab.web", "--debug")} <= checked


def test_documented_euclid_polish_commands_parse() -> None:
    found = [words[1:] for _, words in DOCUMENTED if words[0] == "euclid-polish"]
    assert found
    for arguments in found:
        app.build_parser().parse_args(arguments)


@pytest.mark.slow
@pytest.mark.tensorflow
def test_readme_shell_commands_run(anywhere: Path) -> None:
    found = [words[1:] for name, words in DOCUMENTED if name == "README.md" and words[0] == "euclid-polish"]
    assert [arguments[0] for arguments in found] == ["simulate", "train", "upsample"]
    for arguments in found:
        if arguments[0] == "train":   # two steps of a one-block network instead of 2000
            steps = arguments.index("--steps") + 1
            arguments = [*arguments[:steps], "2", *arguments[steps + 1:], "--set", "num_res_blocks=1",
                         "--set", "evaluate_every=1", "--set", "lr_warmup_steps=0"]
        assert app.main(arguments) == 0, arguments
    assert ep.Image.from_fits("demo/sr.fits").shape == (256, 256, 4)


@pytest.mark.tensorflow
def test_documented_training_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    # These import TensorFlow; the other tests of this module run without it.
    from euclid_polish.training.origin import read_origin
    from euclid_polish.training.run_setup import write_run_files
    from euclid_polish_lab.training import members
    from scripts import train_ensemble

    script = "scripts/train_ensemble.py"
    found = [words[words.index(script) + 1:] for name, words in DOCUMENTED
             if name == "production_training.md" and script in words]
    args = [train_ensemble.parse_args(words) for words in found]
    assert [item.mode for item in args] == ["add", "continue", "add", "continue", "fork"]
    production, resumed, comparison = args[:3]
    (spec,) = train_ensemble.build_specs(production, tmp_path)
    recipe = spec.recipe(batch_size=production.batch_size, evaluate_every=production.evaluate_every,
                         checkpoint_metric=production.checkpoint_metric)
    assert recipe.replace(seed=None) == TrainingRecipe.euclid_polish(real_equivariance_tiles=production.real_equivariance_tiles)
    assert len(train_ensemble.build_specs(comparison, tmp_path)) == 2

    # The command for a run that was cut off changes nothing that the run recorded.
    member = tmp_path / spec.name
    started = recipe.replace(seed=resumed.base_seed)
    files: dict[str, Any] = {"forked_from": None, "record": {}, "learned_knee_bounds": None, "data": None}
    write_run_files(str(member), started, EUCLID, new=True, **files)
    monkeypatch.setattr(members, "continued_from", lambda folder: 1000)
    resumed.members = spec.name
    (again,) = train_ensemble.build_specs(resumed, tmp_path)
    schedule = members.continued_run_settings(str(member), {"batch_size": resumed.batch_size})
    write_run_files(str(member), again.recipe(started.network, **schedule), EUCLID, new=False, **files)
    said = capsys.readouterr().out
    assert members.CHANGED_PREFIX not in said and "one-shot" not in said
    origin = read_origin(member)
    assert origin["one_shot"] and again.seed == origin["seed"]
