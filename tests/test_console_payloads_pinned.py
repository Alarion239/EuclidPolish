"""The console's JSON payloads of the Models and Sky pages on a small ensemble, pinned.

One tiny STARFULL ensemble (fake member inference, real cube caches, fits and
figures) and one tiny store of every kind of real tile are built, and each payload
function is compared with ``tests/golden/console_payloads.json``. Rewrite the
reference with ``python -m tests.test_console_payloads_pinned``, and only when a
change of the payloads is intended.
"""
from __future__ import annotations

import base64
import json
import math
import re
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from euclid_polish import ensemble_registry as er
from euclid_polish.config import Config
from euclid_polish.ensemble import member_fingerprint
from euclid_polish.eval.spatial_gate import save_spatial_gate
from euclid_polish.eval.subsets import eval_subset
from euclid_polish.observability import JobLog, JobRecord
from euclid_polish.web import fasrc_jobs
from euclid_polish.web.helpers import ensemble_viz as ev
from euclid_polish.web.helpers import experiments, milestones, model_catalog, real_tiles, sky_atlas
from euclid_polish.web.helpers import universal_models as um
from tests import _real_fixtures as real
from tests._ensemble_cube_cache_fixtures import N_FIELDS, Cap, add_member, make_env, member_dir

REFERENCE = Path(__file__).resolve().parent / "golden" / "console_payloads.json"
BANDS = ("VIS", "Y_E", "J_E", "H_E")
#: Rounding of the fits and the FFTs on another processor; the test compares within it.
RTOL = 2e-3
ATOL = 1e-5
#: Longer series are pinned by their sums.
LONG = 24
LOG_HEADER = ("step,wall_time,loss,psnr_stretched,psnr_raw,psnr_vis,psnr_y_e,psnr_j_e,"
              "psnr_h_e,gnorm_avg,gnorm_max,clip_norm,duration_s,combined_loss,is_baseline\n")
RECIPES = {
    1: {"loss_norm": "l1", "asinh_knee": 10.0},
    2: {"loss_norm": "l2", "asinh_knees": [0.1, 10.0], "output_knee": 10.0},
    3: {"loss_norm": "l1", "asinh_knee": 100.0, "bootstrap": 0.7},
}
UNIVERSAL = {
    "asinh_knees": [0.1, 1.0, 10.0], "knee_loss": "balanced", "num_res_blocks": 16,
    "learned_output_knee": {"init_e": 10.0, "min_e": 0.1, "max_e": 1e4}, "isotropy_penalty": 0.5,
    "batch_size": 4, "crops_per_field": 8, "jit_compile": True, "mixed_precision": True}
#: Values that name the moment or the machine of a run.
VOLATILE = re.compile(r"(mtime|_at|_ns|_s|seconds|timing|created|finished|host|commit|sha)$|^(timing_s|member_inference)")
#: Modification times, hashes of files and UTC stamps inside a text.
MARKS = re.compile(r"\d{10,}|\b[0-9a-f]{12,}\b|\d{8}T?-?\d{6}Z?(-[0-9a-f]{6})?")


def _write_member(base: Path, number: int, recipe: dict[str, Any]) -> None:
    folder = member_dir(base, number)
    rows = "".join(
        f"{step},{1_790_000_000 + step},0.5,{40 + step / 1000 + number},90,39,41,40,40,3.0,9.0,5,"
        f"{100 + step / 100},0.1,{'1' if step == 1000 else ''}\n" for step in (1000, 2000))
    (folder / "training_log.csv").write_text(LOG_HEADER + rows)
    (folder / "origin.json").write_text(json.dumps({
        "starless": False, "seed": 1000 + number, "target_steps": 2000, "commit": "abc1234",
        "created_at": "2026-09-01T00:00:00Z", "noise_model": 5, **recipe}))


def _record_job(jobid: str, names: list[str], state: str, mode: str, **params: str) -> None:
    fasrc_jobs.JOBLOG.record_submission(JobRecord(
        jobid=jobid, step_id="ensemble_train", label="Train", state=state,
        submitted_at=f"2026-09-2{jobid[-1]}T00:00:00Z",
        params_json=json.dumps({"mode": mode, "member_names": ",".join(names), **params})))


def _score_universal(base: Path, name: str, mean: float) -> None:
    store = Path(ev.universal_scores_dir())
    store.mkdir(parents=True, exist_ok=True)
    index = store / ev.UNIVERSAL_SCORES_INDEX
    scores = json.loads(index.read_text()) if index.is_file() else {
        "schema": ev.UNIVERSAL_SCORES_SCHEMA, "identity": ev.universal_score_identity(), "models": {}}
    scores["models"][name] = {"fingerprint": member_fingerprint(str(base / name)),
                              "integrated": [mean] * 4, "mean": mean, "n_fields": 3}
    index.write_text(json.dumps(scores))


def _ensemble(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    env = make_env(tmp_path, monkeypatch)
    monkeypatch.setattr(Config, "EUCLID_INFERENCE_DIR", str(tmp_path / "euclid_inference"))
    monkeypatch.setattr(fasrc_jobs, "JOBLOG", JobLog(str(tmp_path / "joblog.csv")))
    monkeypatch.setattr(model_catalog, "PANEL_FIRST_MODEL", 0)
    base = env["base"]
    for number, recipe in RECIPES.items():
        _write_member(base, number, recipe)
    er.add_universal_entry(str(base), "238")
    add_member(base, 238)
    _write_member(base, 238, UNIVERSAL)
    _record_job("41", ["member_01", "member_02"], "COMPLETED", "add", steps="2000")
    _record_job("42", ["member_02"], "RUNNING", "continue")
    regime = env["regime"]
    save_spatial_gate(real.uniform_gate(env["labels"]), str(regime / "spatial_gate_combiner"))
    pruned = real.uniform_gate(env["labels"][:2])
    pruned.fit_meta.update({"complete": True, "steps": 10, "steps_run": 10})
    save_spatial_gate(pruned, str(regime / "spatial_gate_two"))
    return env


def _cells(diag: str) -> list[tuple[int, int]]:
    """Two cells of one heatmap that hold sampled pixels."""
    samples = json.loads(Path(ev.diag_samples_path(False)).read_text())
    cells = sorted((int(i), int(j)) for i, j in (key.split(",") for key in samples[diag]))
    return [cells[0], cells[len(cells) // 2]]


def _trace(diag: str, i: int, j: int, kind: str | None, band: str) -> dict[str, Any]:
    """The back-trace of one cell, its image stamps as their summed planes."""
    out = ev.pixel_trace(False, diag, i, j, kind, band=band, half=3, max_stamps=2)
    for stamp in out["stamps"]:
        for key in ("hr", "sr", "std", "lr"):
            pixels = np.frombuffer(base64.b64decode(stamp[key]), np.float32).astype(np.float64)
            stamp[key] = pixels.tolist()
    return out


def ensemble_payloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, Any]]:
    """Name and payload, in the order in which the console's jobs write them."""
    env = _ensemble(tmp_path, monkeypatch)
    regime, base = env["regime"], env["base"]

    def files(stage: str) -> Iterator[tuple[str, Any]]:
        for path in sorted(regime.glob("*.json")):
            yield f"{stage}/{path.name}", json.loads(path.read_text())
        for path in sorted(regime.glob("cubes*/*.json")):
            yield f"{stage}/{path.parent.name}/{path.name}", json.loads(path.read_text())

    yield "status before", ev.ensemble_status(False)
    yield "fit rbf", ev.job_combiner_fit(Cap(), num_images=N_FIELDS, n_kernels=4, score_test=False)
    yield "evaluate", ev.job_ensemble_evaluate(Cap(), num_images=N_FIELDS, starless=False)
    yield from files("evaluated")
    yield "evaluate again", ev.job_ensemble_evaluate(Cap(), num_images=N_FIELDS, starless=False)
    yield "gate payload", ev.compute_combiner_payload(False, model_kind="spatial_gate")
    yield "compare", ev.job_combiner_compare(Cap(), starless=False, blackout_fields=2)
    yield "compare reports", ev.compare_reports(False)
    ev.update_member_psnr_cache(
        {f"member_{n:02d}": {"fingerprint": member_fingerprint(str(member_dir(base, n))),
                             "psnr": 40.0 + n, "n_scored": 100} for n in RECIPES},
        eval_subset(str(env["records"])),
        records_fp=ev._member_scoring_records_fingerprint(str(env["records"]), "test"))
    _score_universal(base, "member_238", 62.0)
    yield from files("compared")
    yield "status", ev.ensemble_status(False)
    yield "status any regime", ev.ensemble_status()
    yield "members", ev.members_payload(False)
    yield "members starless", ev.members_payload(True)
    for name in ("member_02", "member_238"):
        yield f"detail {name}", ev.member_detail(name)
    yield "curves", ev.training_curves_payload()
    yield "variants", ev.combiner_variants(False)
    yield "overview", ev.ensemble_overview(False)
    yield "overview starless", ev.ensemble_overview(True)
    yield "knee status", ev.knee_psnr_status(False)
    yield "knee fields", ev.knee_psnr_fields(False)
    yield "band evals", {band: ev.read_band_evals(False, band) for band in BANDS[1:]}
    for diag in ("std_err", "bright_std"):
        for i, j in _cells(diag):
            for kind, band in ((None, "VIS"), ("spatial_gate", "VIS"), (None, "J_E")):
                yield f"trace {diag} {i},{j} {kind} {band}", _trace(diag, i, j, kind, band)
    yield "universal", um.universal_payload()
    yield "catalog", model_catalog.catalog_payload()
    yield "production", model_catalog.production_summary()
    yield "recipes", [ev.job_member_recipe(job, 0) for job in ev.training_jobs()]
    yield "promote", ev.job_combiner_promote(Cap(), starless=False, variant="spatial_gate_two", force=True)
    yield "variants promoted", ev.combiner_variants(False)
    yield "overview promoted", ev.ensemble_overview(False)
    er.archive_member_entry(str(base), "member_03", zip_path="models/x.zip", commit=None)
    yield "evaluate archived", ev.job_ensemble_evaluate(Cap(), num_images=N_FIELDS, starless=False)
    yield from files("archived")


def tile_payloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, Any]]:
    """The real tiles of every source, the model catalog and the experiments."""
    store = real.point_store(tmp_path, monkeypatch)
    real.stub_regime(tmp_path, monkeypatch, universal=("238·psnr",))
    monkeypatch.setattr(model_catalog, "PANEL_FIRST_MODEL", 0)
    real.make_nexus_field()
    real.make_pair()
    real.make_eval_store()
    real.make_poster(store["poster"])
    real.make_real_field()
    yield "sources", real_tiles.sources_payload()
    entries = [entry for source in real_tiles.SOURCES for entry in real_tiles.list_entries(source)]
    yield "entries", [entry.to_dict() for entry in entries]
    yield "headers", {entry.ref: dict(real_tiles.lr_header(entry)) for entry in entries}
    yield "tiles", {
        entry.ref: [float(v) for v in real_tiles.get_tile(entry.source, entry.id).lr_e.sum((0, 1))]
        for entry in entries}
    yield "planes", {entry.ref: [[p["band"], float(p["data"].sum())] for p in real_tiles.jwst_planes(entry)]
                     for entry in entries}
    yield "catalog", model_catalog.catalog_payload()
    yield "specs", [spec.to_dict() for spec in model_catalog.list_specs()]
    runner = real.StubRunner()
    refs = [(entry.source, entry.id) for entry in entries if entry.model_ready][:2]
    yield "experiment", experiments.run_experiment(
        refs, ["production", "mean", "member:1", "universal:238"], runner=runner)
    yield "experiments", experiments.list_experiments()
    yield "outputs", {entry.ref: real_tiles.tile_outputs(entry, model_catalog.current_fingerprints())
                      for entry in entries}
    yield "disk", real_tiles.disk_usage(entries[0])
    yield "layers", sky_atlas.layers_payload()
    yield "milestones", {name: milestones.read_scores(name) for name in ("member_238",)}


SUITES: dict[str, Callable[[Path, pytest.MonkeyPatch], Iterator[tuple[str, Any]]]] = {
    "ensemble": ensemble_payloads, "tiles": tile_payloads}


def _summary(value: Any) -> Any:
    """Long series and images as their length, sum and first moment.

    A cell that holds one sample more or less on another processor then moves a
    number instead of the shape of the payload.
    """
    if isinstance(value, dict):
        if len(value) > LONG:
            return {"n_keys": len(value), "entries": sum(len(v) for v in value.values())}
        return {key: _summary(v) for key, v in value.items()}
    if not isinstance(value, list):
        return value
    try:
        numbers = np.asarray([0.0 if v is None else v for v in value], np.float64).ravel()
    except (TypeError, ValueError):
        return [_summary(v) for v in value]
    if len(value) and isinstance(value[0], str | dict) or len(numbers) <= LONG:
        return value
    return {"n": len(numbers), "sum": float(numbers.sum()),
            "moment": float((numbers * np.arange(len(numbers))).sum() / len(numbers))}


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


def run_suite(name: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as monkeypatch:
        root = str(Path(folder).resolve())
        return {key: _plain(value, root) for key, value in SUITES[name](Path(root), monkeypatch)}


def pinned(name: str) -> dict[str, Any]:
    return _summary(json.loads(json.dumps(run_suite(name))))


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


@pytest.mark.parametrize("name", sorted(SUITES))
def test_the_console_payloads_are_the_pinned_ones(name: str) -> None:
    reference = json.loads(REFERENCE.read_text())[name]
    differences = _differences(pinned(name), reference, name)
    assert not differences, "\n".join(differences[:20])


if __name__ == "__main__":
    REFERENCE.write_text(json.dumps({name: pinned(name) for name in SUITES}, separators=(",", ":")) + "\n")
