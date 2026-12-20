"""The cluster side of the console: addresses, job scripts, answers and the commands sent to the cluster."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from tests.golden.make_cluster_golden import REFERENCE, describe


@pytest.fixture
def both(tmp_path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], dict[str, Any]]:
    return describe(tmp_path.resolve(), monkeypatch), json.loads(REFERENCE.read_text(encoding="utf-8"))


def _differences(now: Any, reference: Any, where: str) -> Iterator[str]:
    if isinstance(now, dict) and isinstance(reference, dict):
        for key in [*reference, *(key for key in now if key not in reference)]:
            if key not in now or key not in reference:
                yield f"{where}/{key}: only {'in the reference' if key in reference else 'now'}"
            else:
                yield from _differences(now[key], reference[key], f"{where}/{key}")
    elif isinstance(now, list) and isinstance(reference, list) and len(now) == len(reference):
        for i, pair in enumerate(zip(now, reference, strict=True)):
            yield from _differences(*pair, f"{where}[{i}]")
    elif now != reference:
        yield f"{where}: {now!r} instead of {reference!r}"


def test_the_cluster_side_is_the_recorded_one(both: tuple[dict, dict]) -> None:
    differences = list(_differences(*both, ""))
    assert not differences, "\n".join(line[:600] for line in differences[:15])
