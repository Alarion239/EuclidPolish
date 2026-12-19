"""The build metadata matches the code: versions, data files and dependencies."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import euclid_polish
from euclid_polish._lazy import EXTRA_FOR_MODULE

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "euclid_polish"
PYPROJECT = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
PROJECT = PYPROJECT["project"]
LIGHT_MODULES = (REPO / "tests" / "light_modules.txt").read_text(encoding="utf-8").split()

#: Import name -> distribution, where the two differ.
DISTRIBUTION = {
    "PIL": "pillow",
    "cv2": "opencv-python-headless",
    "skimage": "scikit-image",
    "sklearn": "scikit-learn",
    "werkzeug": "flask",
}

#: Files in the package that nothing opens at run time.
NOT_SHIPPED = {"web/spa_redirect_cases.json"}     # shared by the Python and the frontend tests


def _requirements(extra: str | None = None) -> set[str]:
    listed = PROJECT["dependencies"] if extra is None else PROJECT["optional-dependencies"][extra]
    names: set[str] = set()
    for requirement in map(Requirement, listed):
        if canonicalize_name(requirement.name) == PROJECT["name"]:
            for nested in requirement.extras:
                names |= _requirements(nested)
        else:
            names.add(canonicalize_name(requirement.name))
    return names


def _package_files(pattern: str):
    return (p for p in PACKAGE.rglob(pattern)
            if p.is_file() and not {"frontend", "node_modules", "__pycache__"} & set(p.relative_to(PACKAGE).parts))


def test_version_is_a_literal_the_build_can_read():
    attr = PYPROJECT["tool"]["setuptools"]["dynamic"]["version"]["attr"]
    assert attr == "euclid_polish.__version__"
    tree = ast.parse((PACKAGE / "__init__.py").read_text(encoding="utf-8"))
    values = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
              and getattr(node.targets[0], "id", "") == "__version__"]
    assert values == [euclid_polish.__version__]


def test_every_data_file_is_in_the_wheel():
    shipped: set[Path] = set()
    for package, patterns in PYPROJECT["tool"]["setuptools"]["package-data"].items():
        folder = REPO.joinpath(*package.split("."))
        for pattern in patterns:
            matches = {p for p in folder.glob(pattern) if p.is_file()}
            assert matches, f"package-data {package}: {pattern!r} matches nothing"
            shipped |= matches
    present = {p for p in _package_files("*") if p.suffix not in {".py", ".pyc", ".md"} and p.name != ".DS_Store"}
    missing = {str(p.relative_to(PACKAGE)) for p in present - shipped} - NOT_SHIPPED
    assert not missing, f"add these to [tool.setuptools.package-data]: {sorted(missing)}"


def test_every_third_party_import_is_declared():
    declared = _requirements().union(*map(_requirements, PROJECT["optional-dependencies"]))
    undeclared: dict[str, str] = {}
    for path in _package_files("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            for top in {module.partition(".")[0] for module in modules}:
                # `scripts` is this repository's own folder; tests/test_layering.py watches it.
                if top in sys.stdlib_module_names or top in {"euclid_polish", "scripts"}:
                    continue
                if canonicalize_name(DISTRIBUTION.get(top, top)) not in declared:
                    undeclared[top] = str(path.relative_to(REPO))
    assert not undeclared


@pytest.mark.parametrize("module", EXTRA_FOR_MODULE)
def test_install_hint_names_an_extra_with_the_module(module):
    assert canonicalize_name(DISTRIBUTION.get(module, module)) in _requirements(EXTRA_FOR_MODULE[module])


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


def test_light_modules_need_only_the_core_dependencies():
    existing = [m for m in LIGHT_MODULES
                if REPO.joinpath(*m.split(".")).with_suffix(".py").is_file()
                or (REPO.joinpath(*m.split(".")) / "__init__.py").is_file()]
    assert "euclid_polish.sky.observation.observation_simulator" in existing
    argument = json.dumps([sorted(_requirements()), existing])
    done = subprocess.run([sys.executable, "-c", _CORE_ONLY, argument],
                          check=True, capture_output=True, text=True, cwd=REPO)
    assert json.loads(done.stdout.splitlines()[-1]) == {}
