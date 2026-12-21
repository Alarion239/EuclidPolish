"""The public names: where they come from, and that getting them stays cheap."""
from __future__ import annotations

import ast
import importlib
import json
import subprocess
import sys
import warnings
from importlib.util import resolve_name
from pathlib import Path

import pytest

import euclid_polish as ep
from euclid_polish import config as config_module
from euclid_polish._lazy import attach
from euclid_polish.config import Config

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "euclid_polish"
#: The lazy packages of the lab are checked as well.
LAB_PACKAGE = REPO / "euclid_polish_lab"

PUBLIC = {
    "load_model": "euclid_polish.inference",
    "SuperResolver": "euclid_polish.inference",
    "ModelSpec": "euclid_polish.inference",
    "Image": "euclid_polish.image",
    "read_euclid_cutouts": "euclid_polish.image.euclid",
    "Band": "euclid_polish.instrument",
    "Instrument": "euclid_polish.instrument",
    "EUCLID": "euclid_polish.instrument",
    "PSF": "euclid_polish.psf",
    "PSFSet": "euclid_polish.psf",
    "PSFModel": "euclid_polish.psf.model",
    "as_psf_model": "euclid_polish.psf.model",
    "ForwardModel": "euclid_polish.forward",
    "EuclidForwardModel": "euclid_polish.forward",
    "Observation": "euclid_polish.forward",
    "noise": "euclid_polish.forward",
    "artifacts": "euclid_polish.forward",
    "SersicScenes": "euclid_polish.sky.generation.sersic_scenes",
    "TrainingRecipe": "euclid_polish.training.recipe",
    "train": "euclid_polish.training.api",
    "ArrayPairs": "euclid_polish.training.data",
    "RecordPairs": "euclid_polish.training.data",
    "SimulatedPairs": "euclid_polish.training.data",
    "Settings": "euclid_polish.settings",
    "get_settings": "euclid_polish.settings",
    "settings_context": "euclid_polish.settings",
    "Config": "euclid_polish.config",
}

LAZY_PACKAGES = sorted(
    ".".join(path.parent.relative_to(REPO).parts)
    for package in (PACKAGE, LAB_PACKAGE)
    for path in package.rglob("__init__.py")
    if "attach(__name__" in path.read_text(encoding="utf-8")
)


def _loaded_after(code: str, *names: str) -> list[str]:
    """Which of ``names`` are in ``sys.modules`` after ``code`` ran in a fresh interpreter."""
    script = f"import json, sys\n{code}\nprint(json.dumps([n for n in {names!r} if n in sys.modules]))"
    done = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, cwd=REPO)
    return json.loads(done.stdout.splitlines()[-1])


def test_top_level_names_are_exactly_the_documented_ones():
    assert set(ep.__all__) == set(PUBLIC)
    assert len(ep.__all__) == len(PUBLIC)
    assert set(PUBLIC) <= set(dir(ep))


@pytest.mark.parametrize("name", PUBLIC)
def test_top_level_name_resolves(name):
    module = PUBLIC[name]
    if name in ("noise", "artifacts"):
        assert getattr(ep, name) is importlib.import_module(f"{module}.{name}")
        return
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "euclid_polish.Config is deprecated", DeprecationWarning)
        assert getattr(ep, name) is getattr(importlib.import_module(module), name)


@pytest.mark.parametrize(("package", "names"), [
    ("euclid_polish.inference", ["load_model", "find_model", "SuperResolver", "ModelSpec"]),
    ("euclid_polish.image", ["Image", "read_euclid_cutouts"]),
    ("euclid_polish.psf", ["PSF", "PSFSet", "PSFModel", "EnsemblePSF", "CallablePSF", "as_psf_model"]),
    ("euclid_polish.forward", ["ForwardModel", "EuclidForwardModel", "Observation", "ObservationModel"]),
    ("euclid_polish.training", ["TrainingRecipe", "train", "TrainingData", "ArrayPairs", "RecordPairs",
                                "SimulatedPairs"]),
])
def test_each_package_exports_its_public_names(package, names):
    module = importlib.import_module(package)
    assert set(names) <= set(module.__all__)
    for name in names:
        assert getattr(module, name) is getattr(ep, name, getattr(module, name))


def test_config_of_the_package_warns_at_every_use():
    for _ in range(2):
        with pytest.warns(DeprecationWarning, match=r"use euclid_polish\.get_settings\(\)") as caught:
            assert ep.Config is Config
        assert len(caught) == 1 and caught[0].filename == __file__
    assert "Config" not in vars(ep)


def test_importing_config_from_the_package_warns_once():
    names: dict[str, object] = {}
    with pytest.warns(DeprecationWarning, match="euclid_polish.Config is deprecated") as caught:
        exec(compile("from euclid_polish import Config", __file__, "exec"), names)
    assert names["Config"] is Config
    assert [warning.filename for warning in caught] == [__file__]


def test_config_of_its_module_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert config_module.Config.DATA_DIR


def test_import_is_light():
    heavy = ("tensorflow", "tf_keras", "matplotlib", "cv2", "numba")
    assert _loaded_after("import euclid_polish\nfrom euclid_polish import Config", *heavy) == []


def test_light_training_modules_do_not_load_tensorflow():
    heavy = ("tensorflow", "tf_keras", "matplotlib", "cv2")
    assert _loaded_after("import euclid_polish.training.kinds", *heavy) == []


def test_training_exports_can_be_monkeypatched(monkeypatch):
    training = importlib.import_module("euclid_polish.training")
    original = training.blur_target_array
    with monkeypatch.context() as patch:
        patch.setattr(training, "blur_target_array", "patched")
        assert importlib.import_module("euclid_polish.training").blur_target_array == "patched"
    assert training.blur_target_array is original


def _static_exports(package: str) -> tuple[dict[str, str], dict[str, str]]:
    """Name -> defining module, from the TYPE_CHECKING block and from the attach table."""
    tree = ast.parse((REPO.joinpath(*package.split(".")) / "__init__.py").read_text(encoding="utf-8"))
    typed: dict[str, str] = {}
    table: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.If) and getattr(node.test, "id", "") == "TYPE_CHECKING":
            for statement in node.body:
                assert isinstance(statement, ast.ImportFrom) and statement.module
                typed |= {alias.asname or alias.name: statement.module for alias in statement.names}
        elif (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
              and getattr(node.value.func, "id", "") == "attach"):
            for submodule, names in ast.literal_eval(node.value.args[1]).items():
                table |= dict.fromkeys(names, resolve_name(f".{submodule}", package))
    return typed, table


@pytest.mark.parametrize("package", LAZY_PACKAGES)
def test_type_checkers_and_runtime_see_the_same_names(package):
    typed, table = _static_exports(package)
    assert table
    assert typed == table


def test_lazy_packages_are_found():
    assert {"euclid_polish", "euclid_polish.image", "euclid_polish.training"} <= set(LAZY_PACKAGES)


# --- attach ----------------------------------------------------------------------------------------------


@pytest.fixture
def demo(tmp_path, monkeypatch):
    """A lazy package ``lazy_demo`` with a plain module, a subpackage and a module that needs TensorFlow."""
    root = tmp_path / "lazy_demo"
    (root / "sub").mkdir(parents=True)
    (root / "core.py").write_text("class Thing: pass\n")
    (root / "sub" / "__init__.py").write_text("")
    (root / "sub" / "part.py").write_text("value = 7\n")
    (root / "needs.py").write_text("import tensorflow\ndef run(): pass\n")
    (root / "broken.py").write_text("import a_module_nobody_has\ndef go(): pass\n")
    (root / "__init__.py").write_text(
        "from euclid_polish._lazy import attach\n"
        "__getattr__, __dir__, __all__ = attach(__name__, {\n"
        "    'core': ['Thing'], 'sub': ['part'], 'needs': ['run'], 'broken': ['go']})\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    before = set(sys.modules)
    yield importlib.import_module("lazy_demo")
    for name in set(sys.modules) - before:
        if name.startswith("lazy_demo"):
            del sys.modules[name]


def test_attach_loads_on_first_use_and_remembers(demo):
    assert "lazy_demo.core" not in sys.modules
    thing = demo.Thing
    assert thing is sys.modules["lazy_demo.core"].Thing
    assert vars(demo)["Thing"] is thing
    assert demo.__all__ == ["Thing", "part", "run", "go"]
    assert set(demo.__all__) <= set(dir(demo))


def test_attach_exports_submodules(demo):
    assert demo.part.value == 7


def test_attach_unknown_name_is_an_attribute_error(demo):
    with pytest.raises(AttributeError, match="lazy_demo.*nothing"):
        _ = demo.nothing


def test_attach_names_the_extra_to_install(demo, monkeypatch):
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    with pytest.raises(ModuleNotFoundError, match=(
            r"lazy_demo\.run needs 'tensorflow': pip install 'euclid-polish\[tensorflow\]' "
            r"\(from a checkout: pip install '\.\[tensorflow\]'\)$")):
        _ = demo.run


def test_attach_does_not_disguise_other_import_errors(demo):
    with pytest.raises(ModuleNotFoundError, match="No module named 'a_module_nobody_has'"):
        _ = demo.go


def test_attach_rejects_a_name_exported_twice():
    with pytest.raises(ValueError, match="'x' from 'a' and 'b'"):
        attach("demo", {"a": ["x"], "b": ["x"]})
