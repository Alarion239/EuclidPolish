"""The tutorial runs as written, and shows what its code prints.

``docs/tutorial.md`` runs block by block in one namespace, in an empty folder. The sections that only simulate
run in a process where TensorFlow and Matplotlib cannot be imported, as after a plain ``pip install .``, and must
print exactly the ``text`` block that follows their code. The whole page runs with ``TrainingRecipe.small``
replaced by a run of two steps, as in ``tests/test_examples.py``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import euclid_polish as ep
from euclid_polish.training.recipe import TrainingRecipe

ROOT = Path(__file__).resolve().parents[1]
TUTORIAL = ROOT / "docs" / "tutorial.md"

#: The sections that the page says run without TensorFlow.
WITHOUT_TENSORFLOW = ("1", "2", "8")

#: The modules that only the ``tensorflow`` extra installs, and the lab.
EXTRA_MODULES = ("tensorflow", "tf_keras", "tensorflow_probability", "cv2", "matplotlib", "euclid_polish_lab")

# Runs the blocks given as JSON in one namespace with the extra modules hidden, and prints what each block printed.
_RUN_WITHOUT_EXTRAS = """
import contextlib, io, json, sys
for module in json.loads(sys.argv[2]):
    sys.modules[module] = None
namespace, printed = {}, []
for number, code in json.loads(sys.argv[1]):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, f"docs/tutorial.md, section {number}", "exec"), namespace)
    printed.append(out.getvalue())
print(json.dumps(printed))
"""


def sections() -> dict[str, tuple[list[str], list[str]]]:
    """The python and text blocks of each numbered section, by its number."""
    found = {}
    for part in re.split(r"^## ", TUTORIAL.read_text(encoding="utf-8"), flags=re.M):
        if number := re.match(r"(\d+)\. ", part):
            blocks = [re.findall(rf"^```{language}\n(.*?)^```", part, re.S | re.M) for language in ("python", "text")]
            found[number[1]] = (blocks[0], blocks[1])
    return found


def test_the_page_names_the_sections_that_need_no_tensorflow() -> None:
    assert "Sections 1, 2 and 8 also run with a plain `pip install .`" in TUTORIAL.read_text(encoding="utf-8")
    assert all(len(sections()[number][0]) == 1 for number in WITHOUT_TENSORFLOW)


def test_the_simulation_runs_without_tensorflow_and_prints_what_the_page_shows(tmp_path: Path) -> None:
    found = sections()
    code = [(number, found[number][0][0]) for number in WITHOUT_TENSORFLOW]
    environment = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-c", _RUN_WITHOUT_EXTRAS, json.dumps(code), json.dumps(EXTRA_MODULES)],
                          capture_output=True, text=True, cwd=tmp_path, env=environment, check=False)
    assert done.returncode == 0, done.stderr
    printed = json.loads(done.stdout.splitlines()[-1])
    assert printed == [found[number][1][0] for number in WITHOUT_TENSORFLOW]
    assert ep.Image.from_fits(str(tmp_path / "lr.fits")).shape == (64, 64, 2)
    assert ep.Image.from_fits(str(tmp_path / "truth.fits")).shape == (128, 128, 2)


@pytest.mark.slow
@pytest.mark.tensorflow
def test_the_tutorial_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("tensorflow")
    monkeypatch.chdir(tmp_path)
    small: Callable[..., TrainingRecipe] = TrainingRecipe.small
    monkeypatch.setattr(TrainingRecipe, "small", lambda steps=2: small(2).replace(
        num_res_blocks=1, evaluate_every=1, lr_warmup_steps=0))
    found = sections()
    assert sorted(found, key=int) == [str(number) for number in range(1, len(found) + 1)]
    namespace: dict[str, Any] = {}
    try:
        for number in sorted(found, key=int):
            for code in found[number][0]:
                exec(compile(code, f"docs/tutorial.md, section {number}", "exec"), namespace)  # noqa: S102
    finally:
        if "plt" in namespace:
            namespace["plt"].close("all")
    assert ep.Image.from_fits("sr.fits").shape == (128, 128, 2)
    assert (tmp_path / "mycam.png").stat().st_size > 0
    assert (tmp_path / "runs" / "mycam" / "polish.json").is_file()
