"""The console's JSON payloads of real tiles, models and experiments, pinned.

One tiny store of every kind of real tile is built, two networks run on it, and
each payload is compared with ``tests/golden/console_payloads.json``. That file
was written when several networks could be combined: of it, the comparison reads
what concerns one network (:func:`_one_network`).
"""
from __future__ import annotations

import json
import math
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from euclid_polish_lab.eval import tile_experiments
from euclid_polish_lab.eval.real_tiles import listing, tile_entry, tile_results
from euclid_polish_lab.eval.stored_models import milestone_scores, model_list, model_specs
from euclid_polish_lab.web.helpers import panel, sky_atlas
from tests import _real_fixtures as real

REFERENCE = Path(__file__).resolve().parent / "golden" / "console_payloads.json"
RTOL = 2e-3
ATOL = 1e-5
#: The models that both the reference and this test run.
MODELS = ("member:member_01", "universal:member_238")
#: The models listed in both.
LISTED = ("member:member_01", "member:member_02", "member:member_03", "universal:member_238")
#: Keys of the reference that described a combination of networks.
COMBINATION_KEYS = {"n_fitted", "note", "combiner_kind", "combiner_fingerprint"}
#: Keys of the tiles of a cached field that counted the networks of its old results.
FIELD_KEYS = {"legacy_members", "legacy_combiners"}
#: Keys that depend on how many models an experiment ran.
NUMBER_KEYS = {"counts"}
#: Keys added since the reference: which network each spec of an experiment stood for.
ADDED_KEYS = {"resolved", "resolved_models"}
#: The active networks of the reference, whose folders had one digit (``member_1``). The registry pads them.
ONE_DIGIT = re.compile(r"(?<=member_)[123](?!\d)|(?<!\d)[123](?=·psnr)")
#: Values that name the moment or the machine of a run.
VOLATILE = re.compile(r"(mtime|_at|_ns|_s|seconds|timing|created|finished|host|commit|sha)$|^(timing_s|member_inference)")
#: Modification times, hashes of files and UTC stamps inside a text.
MARKS = re.compile(r"\d{10,}|\b[0-9a-f]{12,}\b|\d{8}T?-?\d{6}Z?(-[0-9a-f]{6})?")


def tile_payloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, Any]]:
    """The real tiles of every source, the list of models and the experiments."""
    store = real.point_store(tmp_path, monkeypatch)
    real.stub_models(tmp_path, monkeypatch, universal=("238·psnr",))
    monkeypatch.setattr(panel, "PANEL_FIRST_MODEL", 0)
    real.make_nexus_field()
    real.make_pair()
    real.make_eval_store()
    real.make_poster(store["poster"])
    real.make_real_field()
    yield "sources", panel.sources_payload()
    entries = [entry for source in listing.TILE_SOURCES for entry in listing.list_entries(source)]
    yield "entries", [entry.to_dict() for entry in entries]
    yield "headers", {entry.ref: dict(listing.required_lr_header(entry)) for entry in entries}
    yield "tiles", {
        entry.ref: [float(v) for v in listing.get_tile(entry.source, entry.id).lr_e.sum((0, 1))]
        for entry in entries}
    yield "planes", {entry.ref: [[p["band"], float(p["data"].sum())] for p in listing.jwst_planes(entry)]
                     for entry in entries}
    yield "catalog", panel.catalog_payload()
    yield "specs", [spec.to_dict() for spec in model_list.list_specs()]
    refs = [(entry.source, entry.id) for entry in entries if entry.model_ready][:2]
    yield "experiment", tile_experiments.run_experiment(refs, list(MODELS), runner=real.StubRunner())
    yield "experiments", tile_experiments.list_experiments()
    yield "outputs", {entry.ref: tile_results.tile_outputs(entry, model_list.current_fingerprints())
                      for entry in entries}
    yield "layers", sky_atlas.layers_payload()
    yield "milestones", {"member_238": milestone_scores.read_scores("member_238")}


def _of_models(value: Any) -> Any:
    """``value`` without what describes other models than :data:`MODELS`."""
    if isinstance(value, dict):
        return {key: _of_models(v) for key, v in value.items()
                if key not in COMBINATION_KEYS | NUMBER_KEYS | ADDED_KEYS and (key in MODELS or not _names_a_model(key))}
    if isinstance(value, list):
        return [_of_models(v) for v in value if not (_names_a_model(v) and v not in MODELS)]
    return value


def _names_a_model(text: Any) -> bool:
    return isinstance(text, str) and (text in ("production", "mean", "rbf")
                                      or text.startswith(("member:", "universal:", "gate:")))


def _one_network(name: str, payload: Any) -> Any:
    """The part of a payload that says the same now and in the reference."""
    if name == "catalog":
        rows = [row for row in payload["models"] if row["spec"] in LISTED]
        return {"regime": payload["regime"], "first_model": payload["first_model"],
                "models": _one_network("specs", rows)}
    if name == "specs":
        return [{key: v for key, v in row.items() if key not in COMBINATION_KEYS}
                for row in payload if row["spec"] in LISTED]
    if name == "entries":
        return [entry | {"extras": {key: v for key, v in entry["extras"].items() if key not in FIELD_KEYS}}
                for entry in payload]
    if name in ("experiment", "experiments", "outputs"):
        return _of_models(payload)
    return payload


def _plain(value: Any, root: str) -> Any:
    """``value`` as JSON gives it back, without paths, times and other marks of a run."""
    if isinstance(value, dict):
        return {str(k): "<volatile>" if VOLATILE.search(str(k)) and v is not None else _plain(v, root)
                for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v, root) for v in value]
    if isinstance(value, str):
        return MARKS.sub("<mark>", value.replace(root, "<tmp>"))
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if hasattr(value, "tolist"):
        return _plain(value.tolist(), root)
    return value if value is None or isinstance(value, bool | int) else str(value)


def _differences(new: Any, old: Any, where: str) -> list[str]:
    if isinstance(new, dict) and isinstance(old, dict):
        if list(new) != list(old):
            return [f"{where}: keys {list(new)} != {list(old)}"]
        return [line for key in new for line in _differences(new[key], old[key], f"{where}/{key}")]
    if isinstance(new, list) and isinstance(old, list):
        if len(new) != len(old):
            return [f"{where}: length {len(new)} != {len(old)}"]
        return [line for i, (a, b) in enumerate(zip(new, old, strict=True))
                for line in _differences(a, b, f"{where}[{i}]")]
    if isinstance(new, float) and isinstance(old, float):
        same = math.isclose(new, old, rel_tol=RTOL, abs_tol=ATOL)
    else:
        same = type(new) is type(old) and new == old
    return [] if same else [f"{where}: {new!r} != {old!r}"]


def test_the_console_payloads_are_the_pinned_ones() -> None:
    text = json.dumps(json.loads(REFERENCE.read_text())["tiles"], ensure_ascii=False)
    reference = json.loads(ONE_DIGIT.sub(lambda digit: f"0{digit[0]}", text))
    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as monkeypatch:
        root = str(Path(folder).resolve())
        payloads = {key: _plain(value, root) for key, value in tile_payloads(Path(root), monkeypatch)}
    differences = [
        line for name, payload in json.loads(json.dumps(payloads)).items()
        for line in _differences(_one_network(name, payload), _one_network(name, reference[name]), name)]
    assert not differences, "\n".join(differences[:20])
