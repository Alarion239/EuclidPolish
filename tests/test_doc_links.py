"""The paths that the guides name exist, and CONTRIBUTING.md lists the layers that the layering test checks.

A guide is README.md, CONTRIBUTING.md, a page of docs/ or the lab's README. A path is checked when it is
written in backticks outside a code block and is either a file of a known kind or starts with a folder of the
repository. It is read from the repository root, or from the folder of the page. A path under a folder that
exists only at run time passes when a page says so: the table of data folders in docs/lab_setup.md, or a code
block of the same page that creates the folder. Relative links are checked by tests/test_examples.py.
"""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from tests.test_layering import LAYERS

ROOT = Path(__file__).resolve().parents[1]
GUIDES = sorted([ROOT / "README.md", ROOT / "CONTRIBUTING.md", ROOT / "euclid-polish-lab" / "README.md",
                 *(ROOT / "docs").glob("*.md")])

#: Endings of the files whose paths are checked wherever they start.
FILE_KINDS = (".py", ".md", ".json", ".toml", ".txt", ".sh", ".sbatch", ".yml", ".in", ".cff")
PATH = re.compile(r"`([\w.\-]+(?:/[\w.\-]*)+)`")


def prose(text: str) -> str:
    """``text`` without its fenced code blocks."""
    return re.sub(r"^```.*?^```", "", text, flags=re.S | re.M)


def code(text: str) -> str:
    """The fenced code blocks of ``text``."""
    return "\n".join(re.findall(r"^```\w*\n(.*?)^```", text, re.S | re.M))


def tracked_top_level() -> set[str]:
    """The files and folders at the repository root that git tracks."""
    names = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return {name.split("/")[0] for name in names.splitlines()}


def run_time_folders() -> set[str]:
    """The folders that the table of data folders in docs/lab_setup.md lists: they exist only at run time."""
    section = (ROOT / "docs" / "lab_setup.md").read_text(encoding="utf-8").split("## Data folders")[1]
    return set(re.findall(r"^\| `([\w.\-]+)/` \|", section.split("\n## ")[0], re.M))


def checked_paths(text: str, top_level: set[str]) -> list[str]:
    """The paths in backticks of ``text`` that must exist."""
    found = []
    for path in PATH.findall(prose(text)):
        if path.endswith(FILE_KINDS) or path.split("/")[0] in top_level:
            found.append(path)
    return found


@pytest.mark.parametrize("guide", GUIDES, ids=lambda path: str(path.relative_to(ROOT)))
def test_named_paths_exist(guide: Path) -> None:
    text = guide.read_text(encoding="utf-8")
    run_time = run_time_folders()
    missing = []
    for path in checked_paths(text, tracked_top_level()):
        first = path.split("/")[0]
        if first in run_time or re.search(rf"[\"'\s]{re.escape(first)}/", code(text)):
            continue
        if not ((ROOT / path).exists() or (guide.parent / path).exists()):
            missing.append(path)
    assert not missing, f"{guide.relative_to(ROOT)} names paths that do not exist: {missing}"


def test_run_time_folders_are_not_in_git() -> None:
    assert run_time_folders() >= {"data", "ckpt"}
    assert not run_time_folders() & {"euclid_polish", "euclid_polish_lab", "scripts", "tests", "docs"}


def test_the_checker_sees_a_wrong_path() -> None:
    text = "Read `euclid_polish/no_such_module.py` and `forward/noise.py`.\n```bash\nls `scripts/gone.py`\n```\n"
    assert checked_paths(text, {"euclid_polish"}) == ["euclid_polish/no_such_module.py", "forward/noise.py"]


def test_contributing_lists_the_layers_of_the_layering_test() -> None:
    text = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\d+) \| (.+?) \|", text.split("## Layers")[1].split("\n## ")[0], re.M)
    documented = tuple(tuple(re.findall(r"`([\w]+)`", units)) for _, units in rows)
    assert [int(number) for number, _ in rows] == list(range(len(LAYERS)))
    assert documented == LAYERS


@pytest.mark.parametrize("folder", [ROOT, ROOT / "euclid-polish-lab"], ids=["library", "lab"])
def test_each_distribution_has_its_readme(folder: Path) -> None:
    project = tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert (folder / project["readme"]).is_file()
