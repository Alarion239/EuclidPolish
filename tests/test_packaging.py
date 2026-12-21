"""The build metadata of both distributions matches the code: versions, packages, data files and dependencies.

The library, euclid-polish, builds from the repository root. The lab, euclid-polish-lab, builds from
euclid-polish-lab/, whose package is a link to euclid_polish_lab/ at the root.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import euclid_polish
from euclid_polish._lazy import EXTRA_FOR_MODULE

REPO = Path(__file__).resolve().parents[1]
LIGHT_MODULES = (REPO / "tests" / "light_modules.txt").read_text(encoding="utf-8").split()


@dataclass(frozen=True)
class Distribution:
    """One project: the folder of its pyproject.toml and the package it ships."""

    folder: Path
    package: str

    @property
    def pyproject(self) -> dict[str, Any]:
        return tomllib.loads((self.folder / "pyproject.toml").read_text(encoding="utf-8"))

    @property
    def project(self) -> dict[str, Any]:
        return self.pyproject["project"]

    @property
    def package_dir(self) -> Path:
        return REPO / self.package


LIBRARY = Distribution(REPO, "euclid_polish")
LAB = Distribution(REPO / "euclid-polish-lab", "euclid_polish_lab")
DISTRIBUTIONS = pytest.mark.parametrize("distribution", [LIBRARY, LAB], ids=["library", "lab"])

#: Import name -> distribution, where the two differ.
DISTRIBUTION_OF = {
    "PIL": "pillow",
    "cv2": "opencv-python-headless",
    "skimage": "scikit-image",
    "sklearn": "scikit-learn",
    "werkzeug": "flask",
}

#: Files in the packages that nothing opens at run time, relative to the repository.
NOT_SHIPPED = {"euclid_polish_lab/web/spa_redirect_cases.json"}   # shared by the Python and the frontend tests

#: This repository's own top-level names: tests/test_layering.py watches the imports between them.
OWN_NAMES = {"euclid_polish", "euclid_polish_lab", "scripts"}


def _names(requirements: list[str]) -> set[str]:
    """The distributions that ``requirements`` install, with euclid-polish replaced by its own requirements."""
    names: set[str] = set()
    for requirement in map(Requirement, requirements):
        if canonicalize_name(requirement.name) == LIBRARY.project["name"]:
            names |= _names(LIBRARY.project["dependencies"])
            for extra in requirement.extras:
                names |= _names(LIBRARY.project["optional-dependencies"][extra])
        else:
            names.add(canonicalize_name(requirement.name))
    return names


def _declared(distribution: Distribution) -> set[str]:
    extras = distribution.project.get("optional-dependencies", {}).values()
    return _names(distribution.project["dependencies"]).union(*map(_names, extras))


def _package_files(distribution: Distribution, pattern: str):
    root = distribution.package_dir
    return (p for p in root.rglob(pattern)
            if p.is_file() and not {"frontend", "node_modules", "__pycache__"} & set(p.relative_to(root).parts))


def test_version_is_a_literal_the_build_can_read():
    attr = LIBRARY.pyproject["tool"]["setuptools"]["dynamic"]["version"]["attr"]
    assert attr == "euclid_polish.__version__"
    tree = ast.parse((LIBRARY.package_dir / "__init__.py").read_text(encoding="utf-8"))
    values = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
              and getattr(node.targets[0], "id", "") == "__version__"]
    assert values == [euclid_polish.__version__]


def test_the_lab_pins_the_library_version():
    assert LAB.project["version"] == euclid_polish.__version__
    pins = [Requirement(text) for text in LAB.project["dependencies"]
            if canonicalize_name(Requirement(text).name) == LIBRARY.project["name"]]
    assert [str(pin.specifier) for pin in pins] == [f"=={euclid_polish.__version__}"]


def test_the_lab_folder_links_to_the_lab_package():
    link = LAB.folder / LAB.package
    assert link.is_symlink()
    # A relative link, so that it resolves in every checkout.
    assert os.readlink(link) == f"../{LAB.package}"
    assert link.resolve() == LAB.package_dir


@DISTRIBUTIONS
def test_each_wheel_holds_exactly_its_own_packages(distribution):
    # The patterns are matched as setuptools matches them; "euclid_polish*" would also take the lab.
    find = distribution.pyproject["tool"]["setuptools"]["packages"]["find"]

    def matches(name: str, patterns: list[str]) -> bool:
        return any(fnmatchcase(name, pattern) for pattern in patterns)

    packages = {".".join(p.parent.relative_to(REPO).parts)
                for top in (LIBRARY.package_dir, LAB.package_dir) for p in top.rglob("__init__.py")
                if not {"frontend", "node_modules"} & set(p.parts)}
    found = {name for name in packages if matches(name, find["include"]) and not matches(name, find.get("exclude", []))}
    assert found == {name for name in packages if name.partition(".")[0] == distribution.package}


@DISTRIBUTIONS
def test_no_license_is_declared_until_the_owners_choose_one(distribution):
    assert not {"license", "license-files"} & set(distribution.project)


@DISTRIBUTIONS
def test_every_data_file_is_in_the_wheel(distribution):
    shipped: set[Path] = set()
    for package, patterns in distribution.pyproject["tool"]["setuptools"]["package-data"].items():
        assert package.partition(".")[0] == distribution.package
        folder = REPO.joinpath(*package.split("."))
        for pattern in patterns:
            matches = {p for p in folder.glob(pattern) if p.is_file()}
            assert matches, f"package-data {package}: {pattern!r} matches nothing"
            shipped |= matches
    present = {p for p in _package_files(distribution, "*")
               if p.suffix not in {".py", ".pyc", ".md"} and p.name != ".DS_Store"}
    missing = {str(p.relative_to(REPO)) for p in present - shipped} - NOT_SHIPPED
    assert not missing, f"add these to [tool.setuptools.package-data] of {distribution.folder}: {sorted(missing)}"


@DISTRIBUTIONS
def test_every_third_party_import_is_declared(distribution):
    declared = _declared(distribution)
    undeclared: dict[str, str] = {}
    for path in _package_files(distribution, "*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            for top in {module.partition(".")[0] for module in modules}:
                if top in sys.stdlib_module_names or top in OWN_NAMES:
                    continue
                if canonicalize_name(DISTRIBUTION_OF.get(top, top)) not in declared:
                    undeclared[top] = str(path.relative_to(REPO))
    assert not undeclared


@pytest.mark.parametrize("module", EXTRA_FOR_MODULE)
def test_install_hint_names_an_extra_with_the_module(module):
    extra = LIBRARY.project["optional-dependencies"][EXTRA_FOR_MODULE[module]]
    assert canonicalize_name(DISTRIBUTION_OF.get(module, module)) in _names(extra)



def test_the_tensorflow_extra_brings_back_distutils_for_tensorflow_probability():
    """TensorFlow Probability 0.25 runs ``import distutils.version`` on its first use, and Python 3.12
    removed ``distutils``; only setuptools puts it back, and a new virtual environment has none."""
    assert "setuptools" in _names(LIBRARY.project["optional-dependencies"]["tensorflow"])

# Hides every installed package that the given requirements do not bring in, then imports the modules.
_CORE_ONLY = """
import importlib, importlib.metadata as metadata, json, pkgutil, sys
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

pending, modules = json.loads(sys.argv[1])
available = set()
while pending:
    name = canonicalize_name(pending.pop())
    if name not in available:
        available.add(name)
        for requirement in map(Requirement, metadata.requires(name) or []):
            if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
                pending.append(requirement.name)
distributions = metadata.packages_distributions()
for found in pkgutil.iter_modules([p for p in sys.path if p.endswith("site-packages")]):
    owners = {canonicalize_name(d) for d in distributions.get(found.name, [found.name])}
    if not owners & available and found.name not in sys.modules and found.name not in sys.stdlib_module_names:
        sys.modules[found.name] = None
failed = {}
for module in modules:
    try:
        importlib.import_module(module)
    except ImportError as error:
        failed[module] = str(error)
print(json.dumps(failed))
"""


def test_light_modules_are_library_modules():
    # The CI job of the library wheel imports these without the lab, so a lab module here must fail, not vanish.
    def on_disk(module: str) -> bool:
        path = REPO.joinpath(*module.split("."))
        return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()

    assert all(module.partition(".")[0] == LIBRARY.package for module in LIGHT_MODULES)
    assert [module for module in LIGHT_MODULES if not on_disk(module)] == []


def test_light_modules_need_only_the_core_dependencies():
    assert "euclid_polish.sky.observation.observation_simulator" in LIGHT_MODULES
    argument = json.dumps([sorted(_names(LIBRARY.project["dependencies"])), LIGHT_MODULES])
    done = subprocess.run([sys.executable, "-c", _CORE_ONLY, argument],
                          check=True, capture_output=True, text=True, cwd=REPO)
    assert json.loads(done.stdout.splitlines()[-1]) == {}
