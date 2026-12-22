"""The import rules of the two packages, checked on the source without importing them.

The library is ``euclid_polish`` and the lab is ``euclid_polish_lab``. A unit is the second part of a
dotted name, so ``euclid_polish.training.api`` and ``euclid_polish_lab.training.members`` are both in
``training``, and the layers below apply to the units of both packages.

* Neither package imports ``scripts``: an installed package does not have them.
* Only the console and the menu program may import ``euclid_polish_lab.web``.
* A module imports only from its own layer or a lower one (:data:`LAYERS`).
* The library never imports the lab (:data:`LAB_IMPORTS`).

These rules take exceptions, listed edge by edge. The lists are exact: a new edge fails, and so
does a listed edge that is gone, so the lists can only shrink.

* No module of the packages or of ``scripts`` imports an old path of a moved module or name
  (``euclid_polish._moved``). The old paths are for code outside the repository.
"""
from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import pytest

from euclid_polish._moved import FINDER, MovedFinder

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = "euclid_polish"
LAB = "euclid_polish_lab"
PACKAGES = (LIBRARY, LAB)

#: The units of the packages (their modules and subpackages), lowest layer first.
LAYERS = (
    ("_lazy", "_moved", "_psf_wing_names", "_training_defaults", "settings", "config", "instrument", "photometry", "io",
     "provenance", "observability"),
    ("image", "psf"),
    ("sky", "population", "tng", "catalog", "visualization", "noise_assessment"),
    ("forward",),
    ("training", "inference", "model", "tracking"),
    ("eval", "studies", "ensemble", "ensemble_registry"),
    ("__main__", "cli", "web"),
)

#: ``importer -> web module`` edges outside the console, still to be removed.
WEB_IMPORTS: set[tuple[str, str]] = set()

#: ``importer -> unit`` edges that climb the layers, still to be removed.
CLIMBING_IMPORTS: set[tuple[str, str]] = set()

#: ``library module -> lab module`` edges, still to be removed.
LAB_IMPORTS: set[tuple[str, str]] = set()


class Edge(NamedTuple):
    """One import: the importing module and the module it names."""

    importer: str
    target: str


def package_modules(root: Path, package: str) -> dict[str, Path]:
    """Dotted name → file of every module under ``root/package``."""
    modules = {}
    for path in sorted((root / package).rglob("*.py")):
        parts = path.relative_to(root).with_suffix("").parts
        modules[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return modules


def _absolute(target: str, importer_package: str) -> str:
    """Resolve ``..module`` against the package that imports it."""
    name = target.lstrip(".")
    climbs = len(target) - len(name)
    if not climbs:
        return target
    parts = importer_package.split(".")
    base = parts[:len(parts) - climbs + 1]
    return ".".join([*base, name] if name else base)


def _literal(node: ast.expr | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _imported_names(node: ast.AST) -> Iterator[tuple[str, list[str]]]:
    """``(module, names)`` of every import a node makes; ``module`` may be relative."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            yield alias.name, []
    elif isinstance(node, ast.ImportFrom):
        yield "." * node.level + (node.module or ""), [alias.name for alias in node.names]
    elif isinstance(node, ast.Call):
        function = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if function in {"import_module", "__import__"} and node.args:
            module = _literal(node.args[0])
            if module:
                yield module, []
        # A lazy package names its submodules as the keys of ``attach(__name__, {...})``.
        elif function == "attach" and len(node.args) == 2 and isinstance(node.args[1], ast.Dict):
            for key, value in zip(node.args[1].keys, node.args[1].values, strict=True):
                module = _literal(key)
                names = value.elts if isinstance(value, (ast.List, ast.Tuple)) else []
                if module:
                    yield f".{module}", [name for item in names if (name := _literal(item))]


def _modules(root: Path, packages: tuple[str, ...]) -> dict[str, Path]:
    return {name: path for package in packages for name, path in package_modules(root, package).items()}


def _imports(root: Path, packages: tuple[str, ...]) -> Iterator[tuple[str, str, list[str]]]:
    """``(importer, module, names)`` of every import in the packages, with ``module`` absolute."""
    for importer, path in _modules(root, packages).items():
        importer_package = importer if path.name == "__init__.py" else importer.rpartition(".")[0]
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            for target, names in _imported_names(node):
                yield importer, _absolute(target, importer_package), names


def import_edges(root: Path, packages: tuple[str, ...]) -> set[Edge]:
    """Every import between modules, at any depth of the source.

    Function-level, ``TYPE_CHECKING``, relative and lazy imports and ``import_module`` of a
    literal all count. ``from a import b`` names ``a.b`` when that is a module, else ``a``. The
    packages are scanned together, so an import from one into another resolves.
    """
    modules = _modules(root, packages)
    edges = set()
    for importer, module, names in _imports(root, packages):
        found = [f"{module}.{name}" if f"{module}.{name}" in modules else module for name in names]
        edges.update(Edge(importer, name) for name in found or [module])
    return edges


def old_path_imports(root: Path, packages: tuple[str, ...], finder: MovedFinder) -> set[tuple[str, str]]:
    """``(importer, old path)`` of every import of a moved module or a moved name."""
    found = set()
    for importer, module, names in _imports(root, packages):
        if finder.new_path(module) is not None:
            found.add((importer, module))
            continue
        found.update((importer, f"{module}.{name}") for name in names
                     if finder.new_path(f"{module}.{name}") is not None or (module, name) in finder.names)
    return found


def unit(module: str) -> str:
    """The top-level unit of a module: ``euclid_polish_lab.eval.grids`` → ``eval``."""
    parts = module.split(".")
    return parts[1] if len(parts) > 1 else ""


def within(module: str, package: str) -> bool:
    return module == package or module.startswith(f"{package}.")


def _in_packages(module: str) -> bool:
    return any(within(module, package) for package in PACKAGES)


def climbing_edges(edges: set[Edge]) -> set[tuple[str, str]]:
    """``(importer, unit)`` of the imports of a higher layer; the web rule covers ``web``."""
    level = {name: n for n, layer in enumerate(LAYERS) for name in layer}
    return {(edge.importer, unit(edge.target)) for edge in edges
            if _in_packages(edge.target) and unit(edge.importer) and unit(edge.target) not in {"", "web"}
            and level[unit(edge.target)] > level[unit(edge.importer)]}


def web_edges(edges: set[Edge]) -> set[tuple[str, str]]:
    """``(importer, web module)`` of the imports of the console from outside it."""
    web = f"{LAB}.web"
    return {(edge.importer, edge.target) for edge in edges
            if within(edge.target, web) and not within(edge.importer, web)}


def lab_edges(edges: set[Edge]) -> set[tuple[str, str]]:
    """``(library module, lab module)`` of the imports of the lab from the library."""
    return {(edge.importer, edge.target) for edge in edges
            if within(edge.importer, LIBRARY) and within(edge.target, LAB)}


def _assert_exact(found: set[tuple[str, str]], allowed: set[tuple[str, str]], name: str) -> None:
    new, gone = sorted(found - allowed), sorted(allowed - found)
    assert not new, f"new imports that break the layering: {new}"
    assert not gone, f"these imports are gone, remove them from {name}: {gone}"


@pytest.fixture(scope="module")
def edges() -> set[Edge]:
    return import_edges(ROOT, PACKAGES)


def test_the_packages_never_import_scripts(edges):
    assert sorted(edge for edge in edges if within(edge.target, "scripts")) == []


def test_only_the_listed_modules_import_the_console(edges):
    _assert_exact(web_edges(edges), WEB_IMPORTS, "WEB_IMPORTS")


def test_only_the_listed_modules_import_a_higher_layer(edges):
    _assert_exact(climbing_edges(edges), CLIMBING_IMPORTS, "CLIMBING_IMPORTS")


def test_every_unit_has_one_layer():
    placed = [name for layer in LAYERS for name in layer]
    assert len(placed) == len(set(placed))
    units = {unit(module) for module in _modules(ROOT, PACKAGES)} - {""}
    assert units - set(placed) == set(), "give these units a layer in LAYERS"
    assert set(placed) - units == set(), "these units are gone, remove them from LAYERS"


def test_the_scanner_finds_every_form_of_import(tmp_path):
    files = {
        "__init__.py": '__getattr__, __dir__, __all__ = attach(__name__, {"low.part": ["thing"]})\n',
        "low/__init__.py": 'from .._lazy import attach\nnames = attach(__name__, {".high": ["web", "x"]})\n',
        "low/part.py": ("import os.path\n"
                        "from typing import TYPE_CHECKING\n"
                        "from . import sibling\n"
                        "from ..high import web, thing\n"
                        "if TYPE_CHECKING:\n"
                        "    from pkg import typed\n"
                        "def run():\n"
                        "    from scripts import tool\n"
                        "    importlib.import_module('pkg.high.deep')\n"
                        "    importlib.import_module(name)\n"),
        "low/sibling.py": "import pkg.high.deep as deep\n",
        "high/__init__.py": "", "high/web.py": "", "high/deep.py": "", "typed.py": "", "_lazy.py": "",
    }
    for name, source in files.items():
        path = tmp_path / "pkg" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")

    assert import_edges(tmp_path, ("pkg",)) == {Edge(*pair) for pair in (
        ("pkg", "pkg.low.part"),
        ("pkg.low", "pkg._lazy"), ("pkg.low", "pkg.high"), ("pkg.low", "pkg.high.web"),
        ("pkg.low.part", "os.path"), ("pkg.low.part", "typing"), ("pkg.low.part", "pkg.low.sibling"),
        ("pkg.low.part", "pkg.high"), ("pkg.low.part", "pkg.high.web"), ("pkg.low.part", "pkg.typed"),
        ("pkg.low.part", "scripts"), ("pkg.low.part", "pkg.high.deep"),
        ("pkg.low.sibling", "pkg.high.deep"),
    )}


def test_the_rules_see_a_climb_and_a_console_import():
    edges = {Edge("euclid_polish_lab.image.records", "euclid_polish_lab.eval.grids"),
             Edge("euclid_polish_lab.eval.grids", "euclid_polish.image.core"),
             Edge("euclid_polish_lab.eval.grids", "euclid_polish_lab.web.jobs"),
             Edge("euclid_polish_lab.web.app", "euclid_polish_lab.web.jobs"),
             Edge("euclid_polish_lab", "euclid_polish_lab.eval"),
             Edge("euclid_polish.image.core", "numpy")}
    assert climbing_edges(edges) == {("euclid_polish_lab.image.records", "eval")}
    assert web_edges(edges) == {("euclid_polish_lab.eval.grids", "euclid_polish_lab.web.jobs")}


@pytest.mark.parametrize(("found", "allowed", "message"), [
    ({("a", "b")}, set(), "new imports"),
    (set(), {("a", "b")}, "remove them from LIST"),
])
def test_an_allow_list_must_match_exactly(found, allowed, message):
    with pytest.raises(AssertionError, match=message):
        _assert_exact(found, allowed, "LIST")


def test_the_library_never_imports_the_lab(edges):
    _assert_exact(lab_edges(edges), LAB_IMPORTS, "LAB_IMPORTS")


def test_the_lab_rule_sees_a_library_import_of_the_lab():
    edges = {Edge("euclid_polish.io", "euclid_polish_lab.io.fasrc_cache"),
             Edge("euclid_polish_lab.io.fasrc_cache", "euclid_polish.io.fits_values"),
             Edge("euclid_polish.training.trainer", "euclid_polish_lab"),
             Edge("euclid_polish_lab.eval.grids", "euclid_polish_lab.io.fasrc_cache"),
             Edge("euclid_polish.training.trainer", "euclid_polish_labs.grids"),
             Edge("euclid_polish.image.core", "numpy")}
    assert lab_edges(edges) == {("euclid_polish.io", "euclid_polish_lab.io.fasrc_cache"),
                                ("euclid_polish.training.trainer", "euclid_polish_lab")}


def test_no_module_imports_an_old_path():
    assert sorted(old_path_imports(ROOT, (*PACKAGES, "scripts"), FINDER)) == []


def test_the_old_path_rule_sees_moved_modules_and_names(tmp_path):
    files = {"pkg/__init__.py": "", "pkg/new/__init__.py": "", "pkg/new/mod.py": "",
             "pkg/user.py": ("from pkg.old import thing\n"
                             "from pkg import gone, new\n"
                             "from pkg.new import Thing, mod\n"
                             "import pkg.new.mod\n"
                             "def run():\n"
                             "    import pkg.old.deep\n")}
    for name, source in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    finder = MovedFinder({"pkg.old": "pkg.new.mod", "pkg.gone": "pkg.new"}, {("pkg.new", "Thing"): "pkg.new.mod"})

    assert old_path_imports(tmp_path, ("pkg",), finder) == {
        ("pkg.user", "pkg.old"), ("pkg.user", "pkg.gone"), ("pkg.user", "pkg.new.Thing"),
        ("pkg.user", "pkg.old.deep")}
