"""The import rules of the package, checked on the source without importing it.

* The package never imports ``scripts``: an installed package does not have them.
* Only the console and the menu program may import ``euclid_polish.web``.
* A module imports only from its own layer or a lower one (:data:`LAYERS`).

The last two rules take exceptions, listed edge by edge. The lists are exact: a new edge
fails, and so does a listed edge that is gone, so the lists can only shrink.

* The library never imports the lab, the modules that ``tests/lab_modules.txt`` names. This
  rule works on modules, not units, because many units hold both, and its exceptions are
  listed the same way in :data:`LAB_IMPORTS`.
"""
from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "euclid_polish"

#: The units of the package (its modules and subpackages), lowest layer first.
LAYERS = (
    ("_lazy", "_moved", "settings", "config", "instrument", "photometry", "io", "provenance", "observability"),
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

#: The lab: one dotted prefix per line, each a module or a package with everything under it.
LAB_MODULES = ROOT / "tests" / "lab_modules.txt"

#: ``library module -> lab module`` edges, still to be removed.
LAB_IMPORTS: set[tuple[str, str]] = {
    # The package re-exports the menu's prompt helpers.
    ("cli", "cli.utils"),
    # The package re-exports JobLog and JobRecord, the ledger of the console's cluster jobs.
    ("observability", "observability.job_log"),
}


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


def import_edges(root: Path, package: str) -> set[Edge]:
    """Every import between modules, at any depth of the source.

    Function-level, ``TYPE_CHECKING``, relative and lazy imports and ``import_module`` of a
    literal all count. ``from a import b`` names ``a.b`` when that is a module, else ``a``.
    """
    modules = package_modules(root, package)
    edges = set()
    for importer, path in modules.items():
        importer_package = importer if path.name == "__init__.py" else importer.rpartition(".")[0]
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            for target, names in _imported_names(node):
                module = _absolute(target, importer_package)
                found = [f"{module}.{name}" if f"{module}.{name}" in modules else module for name in names]
                edges.update(Edge(importer, name) for name in found or [module])
    return edges


def unit(module: str) -> str:
    """The top-level unit of a module: ``euclid_polish.eval.grids`` → ``eval``."""
    parts = module.split(".")
    return parts[1] if len(parts) > 1 else ""


def within(module: str, package: str) -> bool:
    return module == package or module.startswith(f"{package}.")


def short(module: str) -> str:
    return module.removeprefix(f"{PACKAGE}.")


def climbing_edges(edges: set[Edge]) -> set[tuple[str, str]]:
    """``(importer, unit)`` of the imports of a higher layer; the web rule covers ``web``."""
    level = {name: n for n, layer in enumerate(LAYERS) for name in layer}
    return {(short(edge.importer), unit(edge.target)) for edge in edges
            if within(edge.target, PACKAGE) and unit(edge.importer) and unit(edge.target) not in {"", "web"}
            and level[unit(edge.target)] > level[unit(edge.importer)]}


def web_edges(edges: set[Edge]) -> set[tuple[str, str]]:
    """``(importer, web module)`` of the imports of the console from outside it."""
    web = f"{PACKAGE}.web"
    return {(short(edge.importer), short(edge.target)) for edge in edges
            if within(edge.target, web) and not within(edge.importer, web)}


def lab_prefixes(path: Path) -> tuple[str, ...]:
    """The entries of a lab list: one per line, without blank lines and ``#`` comments."""
    lines = (line.partition("#")[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
    return tuple(line for line in lines if line)


def lab_edges(edges: set[Edge], lab: tuple[str, ...]) -> set[tuple[str, str]]:
    """``(library module, lab module)`` of the imports of the lab from outside it."""
    def in_lab(module: str) -> bool:
        return any(within(module, prefix) for prefix in lab)

    return {(short(edge.importer), short(edge.target)) for edge in edges
            if within(edge.target, PACKAGE) and in_lab(edge.target) and not in_lab(edge.importer)}


def _assert_exact(found: set[tuple[str, str]], allowed: set[tuple[str, str]], name: str) -> None:
    new, gone = sorted(found - allowed), sorted(allowed - found)
    assert not new, f"new imports that break the layering: {new}"
    assert not gone, f"these imports are gone, remove them from {name}: {gone}"


@pytest.fixture(scope="module")
def edges() -> set[Edge]:
    return import_edges(ROOT, PACKAGE)


def test_the_package_never_imports_scripts(edges):
    assert sorted(edge for edge in edges if within(edge.target, "scripts")) == []


def test_only_the_listed_modules_import_the_console(edges):
    _assert_exact(web_edges(edges), WEB_IMPORTS, "WEB_IMPORTS")


def test_only_the_listed_modules_import_a_higher_layer(edges):
    _assert_exact(climbing_edges(edges), CLIMBING_IMPORTS, "CLIMBING_IMPORTS")


def test_every_unit_has_one_layer():
    placed = [name for layer in LAYERS for name in layer]
    assert len(placed) == len(set(placed))
    units = {unit(module) for module in package_modules(ROOT, PACKAGE)} - {""}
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

    assert import_edges(tmp_path, "pkg") == {Edge(*pair) for pair in (
        ("pkg", "pkg.low.part"),
        ("pkg.low", "pkg._lazy"), ("pkg.low", "pkg.high"), ("pkg.low", "pkg.high.web"),
        ("pkg.low.part", "os.path"), ("pkg.low.part", "typing"), ("pkg.low.part", "pkg.low.sibling"),
        ("pkg.low.part", "pkg.high"), ("pkg.low.part", "pkg.high.web"), ("pkg.low.part", "pkg.typed"),
        ("pkg.low.part", "scripts"), ("pkg.low.part", "pkg.high.deep"),
        ("pkg.low.sibling", "pkg.high.deep"),
    )}


def test_the_rules_see_a_climb_and_a_console_import():
    edges = {Edge("euclid_polish.image.core", "euclid_polish.eval.grids"),
             Edge("euclid_polish.eval.grids", "euclid_polish.image.core"),
             Edge("euclid_polish.eval.grids", "euclid_polish.web.jobs"),
             Edge("euclid_polish.web.app", "euclid_polish.web.jobs"),
             Edge("euclid_polish", "euclid_polish.eval"),
             Edge("euclid_polish.image.core", "numpy")}
    assert climbing_edges(edges) == {("image.core", "eval")}
    assert web_edges(edges) == {("eval.grids", "web.jobs")}


@pytest.mark.parametrize(("found", "allowed", "message"), [
    ({("a", "b")}, set(), "new imports"),
    (set(), {("a", "b")}, "remove them from LIST"),
])
def test_an_allow_list_must_match_exactly(found, allowed, message):
    with pytest.raises(AssertionError, match=message):
        _assert_exact(found, allowed, "LIST")


def test_the_library_never_imports_the_lab(edges):
    _assert_exact(lab_edges(edges, lab_prefixes(LAB_MODULES)), LAB_IMPORTS, "LAB_IMPORTS")


def test_every_lab_entry_is_a_module_of_the_package():
    lab = lab_prefixes(LAB_MODULES)
    modules = package_modules(ROOT, PACKAGE)
    assert [entry for entry in lab if entry not in modules] == [], "these lab entries are gone"
    assert len(lab) == len(set(lab)), "a lab entry is listed twice"
    assert [(entry, other) for entry in lab for other in lab
            if entry != other and within(entry, other)] == [], "a lab entry lies under another"


def test_the_lab_rule_sees_a_library_import_of_the_lab(tmp_path):
    listed = tmp_path / "lab.txt"
    listed.write_text("# the lab\n\neuclid_polish.eval\neuclid_polish.io.fasrc_cache  # cluster cache\n",
                      encoding="utf-8")
    edges = {Edge("euclid_polish.io", "euclid_polish.io.fasrc_cache"),
             Edge("euclid_polish.io.fasrc_cache", "euclid_polish.io.atomic"),
             Edge("euclid_polish.training.trainer", "euclid_polish.eval.grids"),
             Edge("euclid_polish.eval.grids", "euclid_polish.io.fasrc_cache"),
             Edge("euclid_polish.training.trainer", "euclid_polish.io.fasrc_cacheless"),
             Edge("euclid_polish.image.core", "numpy")}
    lab = lab_prefixes(listed)
    assert lab == ("euclid_polish.eval", "euclid_polish.io.fasrc_cache")
    assert lab_edges(edges, lab) == {("io", "io.fasrc_cache"), ("training.trainer", "eval.grids")}
