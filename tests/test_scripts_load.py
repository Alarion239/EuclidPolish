"""Every script imports, so a name that moved in the library is missed here and not first on FASRC."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
#: Packages that single scripts need and that the environment of the project does not have.
OPTIONAL_PACKAGES = {"mocpy", "onnx", "onnxruntime", "tf2onnx"}


@pytest.mark.parametrize("name", sorted(path.stem for path in SCRIPTS.glob("*.py") if path.stem != "__init__"))
def test_script_imports(name):
    try:
        importlib.import_module(f"scripts.{name}")
    except ModuleNotFoundError as exc:
        if exc.name not in OPTIONAL_PACKAGES:
            raise
        pytest.skip(f"{exc.name} is not installed")
