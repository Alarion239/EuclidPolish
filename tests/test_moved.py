"""Old import paths of moved modules and names (euclid_polish/_moved.py).

The mechanism is tested on a small package written to a temporary folder, with its own finder, so the tests
neither depend on nor change the real table. The last tests check the real table.
"""

from __future__ import annotations

import importlib
import json
import os
import pickle
import runpy
import subprocess
import sys
import warnings
from collections.abc import Iterator
from pathlib import Path

import pytest

from euclid_polish import _moved
from euclid_polish._moved import MovedFinder

REPO = Path(__file__).resolve().parents[1]

FILES = {
    "mvpkg/__init__.py": "",
    "mvpkg/new/__init__.py": ("from mvpkg._finder import moved_attribute\n"
                              "def __getattr__(name):\n"
                              "    return moved_attribute(__name__, name)\n"),
    "mvpkg/new/mod.py": ("class Thing:\n    pass\n"
                         "_private = 1\n"
                         "def value():\n    return _private\n"
                         "if __name__ == '__main__':\n"
                         "    import mvpkg\n    mvpkg.ran_as_main = __file__\n"),
    "mvpkg/new/deep/__init__.py": "",
    "mvpkg/new/deep/leaf.py": "WHERE = 'deep'\n",
    "mvpkg/new/other.py": "WHERE = 'other'\n",
    "mvpkg/old_x.py": "WHERE = 'old_x'\n",
    # A file left at an old path whose new module is missing.
    "mvpkg/stale.py": "WHERE = 'stale'\n",
    # A new home whose package needs a dependency that is not installed.
    "mvpkg/broken/__init__.py": "import mv_missing_dependency\n",
    # The same call chain as euclid_polish._moved.moved_attribute, which the warning's stack level counts.
    "mvpkg/_finder.py": ("FINDER = None\n"
                         "def moved_attribute(module, name):\n"
                         "    return FINDER.attribute(module, name)\n"),
}

MODULES = {
    "mvpkg.old": "mvpkg.new.mod",
    "mvpkg.oldpkg": "mvpkg.new",
    # A longer prefix wins over a shorter one, whatever the order of the table.
    "mvpkg.oldpkg.deep.leaf": "mvpkg.new.other",
    "mvpkg.stale": "mvpkg.new.gone",
    # A new home in a package that is not installed, and one whose package fails on a dependency.
    "mvpkg.away": "mv_uninstalled.sub",
    "mvpkg.oldbroken": "mvpkg.broken.mod",
}
NAMES = {("mvpkg.new", "Thing"): "mvpkg.new.mod", ("mvpkg.new", "Away"): "mv_uninstalled.sub"}
DISTRIBUTIONS = {"mvpkg": "mv-package", "mv_uninstalled": "mv-uninstalled"}


@pytest.fixture
def package(tmp_path: Path) -> Iterator[MovedFinder]:
    for name, source in FILES.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    finder = MovedFinder(MODULES, NAMES, DISTRIBUTIONS)
    sys.path.insert(0, str(tmp_path))
    sys.meta_path.insert(0, finder)
    importlib.invalidate_caches()
    importlib.import_module("mvpkg._finder").FINDER = finder
    try:
        yield finder
    finally:
        sys.meta_path.remove(finder)
        sys.path.remove(str(tmp_path))
        for name in [name for name in sys.modules if name == "mvpkg" or name.startswith("mvpkg.")]:
            del sys.modules[name]


def _import_quietly(name: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return importlib.import_module(name)


def test_an_old_path_is_the_same_module_with_its_own_name(package):
    old = _import_quietly("mvpkg.old")
    new = importlib.import_module("mvpkg.new.mod")
    assert old is new
    assert sys.modules["mvpkg.old"] is new
    assert old.__name__ == old.__spec__.name == "mvpkg.new.mod"
    assert importlib.import_module("mvpkg").old is new
    assert old._private == 1


def test_an_old_package_path_reaches_its_submodules(package):
    assert _import_quietly("mvpkg.oldpkg") is importlib.import_module("mvpkg.new")
    assert _import_quietly("mvpkg.oldpkg.mod") is importlib.import_module("mvpkg.new.mod")


def test_the_longest_prefix_wins(package):
    assert package.new_path("mvpkg.oldpkg.deep.leaf") == "mvpkg.new.other"
    assert package.new_path("mvpkg.oldpkg.deep") == "mvpkg.new.deep"
    assert _import_quietly("mvpkg.oldpkg.deep.leaf").WHERE == "other"


def test_a_prefix_matches_only_whole_parts_of_a_name(package):
    assert package.new_path("mvpkg.old_x") is None
    assert importlib.import_module("mvpkg.old_x").WHERE == "old_x"


def test_a_missing_new_module_is_not_found(package):
    with pytest.raises(ModuleNotFoundError):
        _import_quietly("mvpkg.old.nothing")


@pytest.mark.parametrize(("old", "new"), [("mvpkg.stale", "mvpkg.new.gone"),
                                          ("mvpkg.oldpkg.nothing", "mvpkg.new.nothing")])
def test_a_missing_new_module_raises_with_its_name_instead_of_importing_the_old_path(package, old, new):
    with pytest.raises(ModuleNotFoundError, match=f"{old} moved to {new}, which is not found") as raised:
        _import_quietly(old)
    assert raised.value.name == new


def test_a_new_home_in_a_package_that_is_not_installed_names_its_distribution(package):
    with pytest.raises(ModuleNotFoundError, match=(
            r"mvpkg.away moved to mv_uninstalled.sub, which is not installed: pip install mv-uninstalled "
            r"\(from a checkout: pip install \. \./mv-uninstalled\)$")) as raised:
        _import_quietly("mvpkg.away")
    assert raised.value.name == "mv_uninstalled.sub"


def test_a_moved_name_in_a_package_that_is_not_installed_names_its_distribution(package):
    new = importlib.import_module("mvpkg.new")
    with warnings.catch_warnings(), pytest.raises(ModuleNotFoundError, match=(
            r"mvpkg.new.Away moved to mv_uninstalled.sub.Away, which is not installed: pip install mv-uninstalled "
            r"\(from a checkout: pip install \. \./mv-uninstalled\)$")):
        warnings.simplefilter("ignore", DeprecationWarning)
        _ = new.Away


def test_a_missing_dependency_of_the_new_home_raises_as_itself(package):
    with pytest.raises(ModuleNotFoundError, match="mv_missing_dependency") as raised:
        _import_quietly("mvpkg.oldbroken")
    assert raised.value.name == "mv_missing_dependency"


def test_the_package_names_the_distribution_of_every_new_package():
    homes = [*_moved.MOVED_MODULES.values(), *_moved.MOVED_NAMES.values()]
    assert {home.partition(".")[0] for home in homes} - {"euclid_polish"} == set(_moved.DISTRIBUTIONS)


def test_an_old_path_of_the_package_without_the_lab_names_the_lab_distribution():
    # The lab hidden the way a missing install hides it: its import fails.
    script = ("import sys\n"
              "sys.modules['euclid_polish_lab'] = None\n"
              "import euclid_polish.web\n")
    run = subprocess.run([sys.executable, "-c", script], cwd=REPO, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(REPO)})
    assert run.returncode != 0
    assert ("euclid_polish.web moved to euclid_polish_lab.web, which is not installed: "
            "pip install euclid-polish-lab (from a checkout: pip install . ./euclid-polish-lab)") in run.stderr


def test_a_monkeypatch_by_the_old_path_changes_the_new_module(package, monkeypatch):
    new = _import_quietly("mvpkg.old")
    monkeypatch.setattr("mvpkg.old._private", 2)
    assert new.value() == 2


def test_a_pickle_that_names_the_old_path_loads_the_moved_class(package):
    new = importlib.import_module("mvpkg.new.mod")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert pickle.loads(b"cmvpkg.old\nThing\np0\n.") is new.Thing


def test_an_old_path_warns_once_at_the_importing_line(package):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import mvpkg.old  # noqa: F401
        del sys.modules["mvpkg.old"]
        import mvpkg.old  # noqa: F401, F811
    moved = [warning for warning in caught if issubclass(warning.category, DeprecationWarning)]
    assert [str(warning.message) for warning in moved] == [
        "mvpkg.old moved to mvpkg.new.mod; import it from there"]
    assert moved[0].filename == __file__


def test_a_moved_name_resolves_and_warns_once_at_the_reading_line(package):
    new = importlib.import_module("mvpkg.new")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from mvpkg.new import Thing
        assert new.Thing is Thing is importlib.import_module("mvpkg.new.mod").Thing
    assert [str(warning.message) for warning in caught] == [
        "mvpkg.new.Thing moved to mvpkg.new.mod.Thing; import it from there"]
    assert caught[0].filename == __file__


def test_reading_a_moved_name_as_an_attribute_warns_at_the_reading_line(package):
    new = importlib.import_module("mvpkg.new")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        thing = new.Thing
    assert thing is importlib.import_module("mvpkg.new.mod").Thing
    assert len(caught) == 1 and caught[0].filename == __file__


def test_an_unknown_name_raises_attribute_error_and_submodules_still_import(package):
    new = importlib.import_module("mvpkg.new")
    assert not hasattr(new, "nothing")
    with pytest.raises(AttributeError, match="module 'mvpkg.new' has no attribute 'nothing'"):
        _ = new.nothing
    from mvpkg.new import other
    assert other.WHERE == "other"


def test_dash_m_on_an_old_path_runs_the_new_module(package):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        result = runpy.run_module("mvpkg.old", run_name="__main__")
    assert result["__file__"] == str(Path(importlib.import_module("mvpkg.new.mod").__file__))
    assert importlib.import_module("mvpkg").ran_as_main == result["__file__"]


def _source_files(folder: Path) -> list[Path]:
    """The Python files under ``folder``; a pull leaves ignored caches and node_modules, which never import."""
    if not folder.is_dir():
        return []
    return [path for path in folder.rglob("*.py")
            if not {"__pycache__", "node_modules"} & set(path.relative_to(folder).parts)]


def test_every_moved_module_of_the_package_is_its_new_module():
    for old, new in _moved.MOVED_MODULES.items():
        assert _import_quietly(old) is importlib.import_module(new), old
        path = REPO.joinpath(*old.split("."))
        assert not path.with_suffix(".py").exists() and not _source_files(path), f"{old} is still on disk"


def test_every_moved_name_of_the_package_resolves_to_its_new_home():
    for (module, name), home in _moved.MOVED_NAMES.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            assert getattr(importlib.import_module(module), name) is getattr(importlib.import_module(home), name)


def test_the_package_puts_its_finder_first():
    assert sys.meta_path[0] is _moved.FINDER


def test_each_old_path_of_the_package_warns_once_in_a_new_interpreter(tmp_path):
    # A new interpreter, because this one may already have imported the old paths. Importing the console
    # writes into the home folder and the data folder, so both are temporary.
    script = (
        "import importlib, json, warnings\n"
        "from euclid_polish import _moved\n"
        "warnings.simplefilter('always')\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    for old in _moved.MOVED_MODULES:\n"
        "        importlib.import_module(old); importlib.import_module(old)\n"
        "    for module, name in _moved.MOVED_NAMES:\n"
        "        getattr(importlib.import_module(module), name); getattr(importlib.import_module(module), name)\n"
        # The console imports TensorFlow Probability, whose own deprecation warnings do not count.
        "print(json.dumps([str(w.message) for w in caught\n"
        "                  if issubclass(w.category, DeprecationWarning) and ' moved to ' in str(w.message)]))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO), "HOME": str(tmp_path / "home"),
           "EUCLID_POLISH_DATA_DIR": str(tmp_path / "data"), "EUCLID_POLISH_DISABLE_AUTO_SSH": "1",
           "MPLBACKEND": "Agg"}
    run = subprocess.run([sys.executable, "-c", script], cwd=REPO, capture_output=True, text=True, check=True,
                         env=env)
    messages = json.loads(run.stdout.splitlines()[-1])
    assert len(messages) == len(_moved.MOVED_MODULES) + len(_moved.MOVED_NAMES)
    assert len(set(messages)) == len(messages)
