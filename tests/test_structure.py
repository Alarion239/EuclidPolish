"""Size limits of the source, checked without importing it.

* No function is longer than :data:`MAX_FUNCTION_LINES`, its docstring included.
* No file is longer than :data:`MAX_FILE_LINES`.
"""
from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("euclid_polish", "euclid_polish_lab", "scripts")
MAX_FUNCTION_LINES = 150
MAX_FILE_LINES = 1000


def long_functions(source: str, limit: int) -> Iterator[str]:
    """Qualified names (``Class.method``, ``outer.inner``) of the functions over ``limit`` lines."""
    def visit(node: ast.AST, prefix: str) -> Iterator[str]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                name = f"{prefix}{child.name}"
                length = (child.end_lineno or child.lineno) - child.lineno + 1
                if not isinstance(child, ast.ClassDef) and length > limit:
                    yield name
                yield from visit(child, f"{name}.")
            else:
                yield from visit(child, prefix)

    yield from visit(ast.parse(source), "")


def sources(root: Path) -> Iterator[tuple[str, str]]:
    """Relative path and text of every Python file under :data:`FOLDERS`."""
    for folder in FOLDERS:
        for path in sorted((root / folder).rglob("*.py")):
            if "node_modules" not in path.parts:
                yield path.relative_to(root).as_posix(), path.read_text(encoding="utf-8")


def test_functions_are_short():
    found = [f"{path}::{name}" for path, text in sources(ROOT) for name in long_functions(text, MAX_FUNCTION_LINES)]
    assert not found, f"split these functions, they are over {MAX_FUNCTION_LINES} lines: {found}"


def test_files_are_short():
    found = [path for path, text in sources(ROOT) if text.count("\n") > MAX_FILE_LINES]
    assert not found, f"split these files, they are over {MAX_FILE_LINES} lines: {found}"


def test_nested_functions_and_methods_are_found():
    source = "class A:\n    def b(self):\n        def c():\n            x = 1\n            return x\n        return c\n"
    assert list(long_functions(source, 2)) == ["A.b", "A.b.c"]
    assert list(long_functions(source, 3)) == ["A.b"]
