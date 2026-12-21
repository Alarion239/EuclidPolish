"""Universal models (web/helpers/universal_models.py and eval/stored_models): training time from
the training log (rollbacks counted, never deduped), the job ledger's recipes and hardware, the
FASRC-only rows, the payload of ``GET /ensemble/universal.json`` (scores, production's own score),
the panel's model-number cutoff, the score job (own store, reuse by fingerprint) and the pull job
(registered BEFORE its rsync, never active). Fakes only: no TensorFlow model, no SSH.

The fixtures number models below :data:`panel.PANEL_FIRST_MODEL`
(257); ``env`` lowers the cutoff to 0 so they are listed, and the cutoff
tests raise it back."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from euclid_polish.config import Config
from euclid_polish.training.target_blur import blur_target_array
from euclid_polish_lab import ensemble_registry as er
from euclid_polish_lab.ensemble_registry import member_fingerprint
from euclid_polish_lab.eval.knee_psnr import KNEE_GRID_E, integrated_psnr, knee_psnr, stretched_truth
from euclid_polish_lab.eval.stored_models import (
    locations,
    milestone_scores,
    milestones,
    model_specs,
    networks,
    score_store,
    scoring,
    training_time,
)
from euclid_polish_lab.io import fasrc_cache
from euclid_polish_lab.observability.job_log import JobLog, JobRecord
from euclid_polish_lab.tracking import default_store
from euclid_polish_lab.web import fasrc_jobs
from euclid_polish_lab.web.helpers import milestones as console_milestones
from euclid_polish_lab.web.helpers import (
    model_archive,
    model_pull,
    model_table,
    panel,
    purge_requests,
    realism_overview,
    training_jobs,
)
from euclid_polish_lab.web.helpers import universal_models as um
from euclid_polish_lab.web.helpers import universal_spectra as us
from euclid_polish_lab.web.remote import STATE

BANDS = ("VIS", "Y_E", "J_E", "H_E")
KNEES6 = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
FIXED = {"asinh_knees": KNEES6, "knee_loss": "balanced", "output_knee": 10.0,
         "num_res_blocks": 32, "batch_size": 4, "crops_per_field": 8, "bootstrap": 0.7,
         "seed": 7, "commit": "abc1234", "created_at": "2026-09-24T00:00:00+00:00",
         "target_steps": 4000}
LEARNED = {"asinh_knees": KNEES6, "knee_loss": "balanced",
           "learned_output_knee": {"init_e": 10.0, "min_e": 0.1, "max_e": 1e4},
           "num_res_blocks": 16, "batch_size": 4, "crops_per_field": 16, "bootstrap": None,
           "seed": 2898473870, "jit_compile": True, "mixed_precision": True,
           "target_steps": 4000}
SINGLE_KNEE = {"asinh_knee": 10.0, "num_res_blocks": 32, "target_steps": 2000}
LOG_HEADER = ("step,wall_time,loss,psnr_stretched,psnr_raw,psnr_vis,psnr_y_e,psnr_j_e,"
              "psnr_h_e,gnorm_avg,gnorm_max,clip_norm,duration_s,combined_loss,is_baseline\n")
T0 = 1_790_000_000.0


class _Cap:
    def __init__(self):
        self.ticks: list[tuple] = []

    def tick(self, *args, **_kwargs):
        self.ticks.append(args)


def _log_text(rows) -> str:
    """``rows`` = (step, wall, duration or None, baseline)."""
    out = [LOG_HEADER]
    for step, wall, duration, baseline in rows:
        out.append(f"{step},{wall},0.5,40,90,39,41,40,40,3.0,9.0,5,"
                   f"{'' if duration is None else duration},0.1,{'1' if baseline else ''}\n")
    return "".join(out)


def _member(base, n, *, origin=None, rows=None, ckpt="ckpt-5"):
    d = os.path.join(base, f"member_{n:02d}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "checkpoint"), "w") as f:
        f.write(f'model_checkpoint_path: "{ckpt}"\n')
    with open(os.path.join(d, f"{ckpt}.index"), "wb") as f:
        f.write(b"idx")
    rows = rows if rows is not None else [(1000, T0, 1800.0, False), (2000, T0 + 1800, 1800.0, False)]
    with open(os.path.join(d, "training_log.csv"), "w") as f:
        f.write(_log_text(rows))
    with open(os.path.join(d, "origin.json"), "w") as f:
        json.dump(origin if origin is not None else SINGLE_KNEE, f)
    return d


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "DEFAULT_CHECKPOINT_DIR", str(tmp_path / "ckpt/wdsr"))
    monkeypatch.setattr(Config, "VIS_DIR", str(tmp_path / "vis"))
    monkeypatch.setattr(Config, "TRACKING_DIR", str(tmp_path / "tracking"))
    monkeypatch.setattr(fasrc_cache, "records_local_dir", lambda: str(tmp_path / "no-records"))
    monkeypatch.setattr(score_store, "N_FIELDS", 2)
    monkeypatch.setattr(model_table, "infer_checkpoint_num_res_blocks", lambda d: 32)
    monkeypatch.setattr(fasrc_jobs, "JOBLOG", JobLog(str(tmp_path / "joblog.csv")))
    monkeypatch.setattr(panel, "PANEL_FIRST_MODEL", 0)   # the fixtures' 170–230 are listed
    return tmp_path


def _regime(env):
    d = os.path.join(str(env), "vis", "ensemble", "starfull")
    os.makedirs(d, exist_ok=True)
    return d


def _job(jobid, names, *, mode="add", state="COMPLETED", partition="gpu", spec=None,
         submitted="2026-10-10T00:00:00Z", ended="2026-10-10T05:00:00", **params):
    key = "member_names" if mode in ("add", "fork") else "members"
    payload = {"mode": mode, key: ",".join(names), **params}
    if spec is not None:
        payload["member_spec"] = json.dumps(spec)
    fasrc_jobs.JOBLOG.record_submission(JobRecord(
        jobid=jobid, step_id="ensemble_train", label="Train", submitted_at=submitted,
        partition=partition, state=state, ended_at=ended, params_json=json.dumps(payload)))


SPEC_LEARNED = {"loss": "l2", "asinh_knees": KNEES6, "knee_loss": "balanced", "output_knee": 10,
                "learn_output_knee": True, "num_res_blocks": 16}
SPEC_FIXED = {"loss": "l2", "asinh_knees": KNEES6, "knee_loss": "balanced", "output_knee": 10,
              "num_res_blocks": 32}
SPEC_HEADS = {"loss": "l2", "asinh_knees": KNEES6, "knee_loss": "balanced", "num_res_blocks": 32}


# ---- training time ----------------------------------------------------------- #

def test_train_time_counts_every_window_including_rollbacks(env, tmp_path):
    rows = [(1000, T0, 100.0, False), (2000, T0 + 100, 110.0, False),
            (3000, T0 + 210, 120.0, False),
            (2000, T0 + 300, None, True),                 # resume marker: no training
            (2000, T0 + 400, 130.0, False),               # rolled back → re-trained
            (3000, T0 + 530, 140.0, False), (4000, T0 + 670, 150.0, False)]
    d = _member(str(tmp_path / "m"), 5, rows=rows)
    t = training_time.train_time(d)
    assert t["hours"] == pytest.approx(round(750.0 / 3600, 4))
    assert t["rows"] == 6 and t["rollback_rows"] == 2 and t["steps"] == 4000
    assert t["first_wall"].startswith("2026-") and t["first_wall"] < t["last_wall"]
    # the same log inside an archived member's tracking zip
    z = tmp_path / "ensemble-member-05.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("training_log.csv", _log_text(rows))
        zf.writestr("checkpoint", "x")
    assert training_time.train_time(str(z)) == t
    missing = training_time.train_time(str(tmp_path / "nowhere"))
    assert missing["hours"] is None and missing["rows"] == 0


# ---- ledger: recipes, universal names, hardware, FASRC rows ------------------ #

def test_ledger_recipes_merge_run_wide_params_with_the_member_spec(env):
    _job("51", ["member_206"], spec=[SPEC_LEARNED], steps="100000")
    _job("52", ["member_207", "member_208"], steps="200000",
         spec=[{**SPEC_LEARNED, "num_res_blocks": 64}, {**SPEC_LEARNED, "num_res_blocks": 32}])
    _job("53", ["member_197", "member_203"], spec=[SPEC_HEADS, {"asinh_knee": 0.3}])
    _job("55", ["member_214"], partition="gpu_test", spec=[SPEC_LEARNED], xla="1", bf16="1",
         batch_size="4", crops_per_field="8")
    _job("56", ["member_220"], asinh_knees="0.1,1,10", output_knee="10", steps="5000")
    recipes = training_jobs.ledger_member_recipes()
    assert recipes["member_207"]["num_res_blocks"] == 64
    assert recipes["member_208"]["num_res_blocks"] == 32 and recipes["member_208"]["learn_output_knee"]
    assert recipes["member_214"]["xla"] and recipes["member_214"]["bf16"]
    assert recipes["member_214"]["crops_per_field"] == 8
    assert recipes["member_220"]["asinh_knees"] == [0.1, 1.0, 10.0]
    assert recipes["member_220"]["output_knee"] == 10.0 and recipes["member_220"]["steps"] == 5000
    assert training_jobs.ledger_universal_names() == {"member_206", "member_207", "member_208",
                                           "member_214", "member_220"}


def test_hardware_and_ledger_jobs_follow_every_job_naming_the_member(env):
    _job("61", ["member_209"], spec=[SPEC_LEARNED], submitted="2026-10-10T00:00:00Z")
    _job("62", ["member_209"], mode="continue", partition="gpu_test",
         submitted="2026-10-11T00:00:00Z")
    _job("63", ["member_214"], partition="gpu_test", spec=[SPEC_LEARNED],
         submitted="2026-10-12T00:00:00Z")
    jobs = um.ledger_jobs("209")
    assert [j["jobid"] for j in jobs] == ["62", "61"] and jobs[0]["task_index"] == 0
    assert um.hardware("member_209") == {"partition": "mixed", "label": "mixed", "jobs": ["62", "61"]}
    assert um.hardware("214") == {"partition": "gpu_test", "label": "A100 MIG slice", "jobs": ["63"]}
    assert um.hardware("member_99") == {"partition": None, "label": None, "jobs": []}


def test_a_fork_inherits_its_sources_knees_so_a_fork_of_a_universal_model_is_one(env):
    """A fork takes its source's knees, output knee and depth (model.py's
    fork path), whatever its own params say: resolved from the source's
    local origin.json, else its ledger recipe (through chains of forks)."""
    base = locations.ensemble_dir()
    _member(base, 196, origin=FIXED)                       # an active universal member
    _member(base, 170)                                     # single knee
    _job("90", ["member_211"], spec=[SPEC_LEARNED], submitted="2026-10-09T00:00:00Z")
    _job("91", ["member_300"], mode="fork", fork_from="member_211", spec=[{"loss": "l1"}],
         submitted="2026-10-10T00:00:00Z")
    _job("92", ["member_301"], mode="fork", fork_from="196", submitted="2026-10-10T01:00:00Z")
    _job("93", ["member_302"], mode="fork", fork_from="member_300",
         submitted="2026-10-10T02:00:00Z")                 # a fork of a fork
    _job("94", ["member_303"], mode="fork", fork_from="member_170",
         spec=[{"asinh_knees": KNEES6, "output_knee": 10}], submitted="2026-10-10T03:00:00Z")
    _job("95", ["member_304"], mode="fork", fork_from="member_305",
         submitted="2026-10-10T04:00:00Z")                 # a cycle: never resolves
    _job("96", ["member_305"], mode="fork", fork_from="member_304",
         submitted="2026-10-10T05:00:00Z")
    _job("97", ["member_306"], mode="fork", fork_from="member_999",
         submitted="2026-10-10T06:00:00Z")                 # unknown source
    recipes = training_jobs.ledger_member_recipes()
    r300 = recipes["member_300"]
    assert r300["asinh_knees"] == KNEES6 and r300["learn_output_knee"] is True
    assert r300["num_res_blocks"] == 16 and r300["fork_from"] == "member_211"
    r301 = recipes["member_301"]                           # from 196's origin.json
    assert r301["output_knee"] == 10.0 and r301["learn_output_knee"] is False
    assert r301["num_res_blocks"] == 32
    assert recipes["member_302"]["learn_output_knee"] is True
    assert recipes["member_303"]["asinh_knees"] is None    # 170 is single-knee
    assert recipes["member_304"]["asinh_knees"] is None
    assert training_jobs.ledger_universal_names() == {"member_211", "member_300", "member_301",
                                           "member_302"}
    # and the pulls / mirror keep the forks out of the ensemble
    assert training_jobs.unregistered_universal_names(base) == ["member_211", "member_300",
                                                     "member_301", "member_302"]
    assert [r["name"] for r in um.fasrc_universal_rows()] == [
        "member_211", "member_300", "member_301", "member_302"]


def test_fasrc_rows_list_only_universal_models_that_live_only_on_fasrc(env):
    base = locations.ensemble_dir()
    er.add_universal_entry(base, "211")
    _member(base, 196, origin=FIXED)
    _member(base, 150)
    er.load_registry(base)
    er.archive_member_entry(base, "member_150", zip_path="models/z.zip", commit=None)
    _job("70", ["member_196"], spec=[SPEC_FIXED], submitted="2026-09-24T00:00:00Z")
    _job("71", ["member_150"], spec=[SPEC_LEARNED], submitted="2026-09-25T00:00:00Z")
    _job("72", ["member_206"], spec=[SPEC_LEARNED], steps="100000",
         submitted="2026-10-08T00:00:00Z", ended="2026-10-08T03:00:00")
    _job("73", ["member_209"], spec=[SPEC_LEARNED], steps="500000", state="TIMEOUT",
         submitted="2026-10-10T00:00:00Z")
    _job("74", ["member_209"], mode="continue", continue_basis="target",
         target_steps="500000", submitted="2026-10-10T12:00:00Z", ended="2026-10-10T15:00:00")
    _job("75", ["member_211"], spec=[SPEC_LEARNED], submitted="2026-10-11T00:00:00Z")
    _job("76", ["member_218"], spec=[SPEC_LEARNED], steps="2000000", state="",
         ended="", submitted="2026-10-13T00:00:00Z")
    _job("77", ["member_203"], spec=[{"asinh_knee": 0.3}], submitted="2026-10-13T01:00:00Z")
    _job("78", ["member_220"], spec=[SPEC_LEARNED], state="OUT_OF_MEMORY",
         submitted="2026-10-13T02:00:00Z")
    rows = um.fasrc_universal_rows()
    # 211 is registered but not on disk (a failed pull, or the mirror removed
    # it): listed again so it can be pulled
    assert [r["name"] for r in rows] == ["member_206", "member_209", "member_211",
                                         "member_218", "member_220"]
    r206, r209, r211, r218, r220 = rows
    assert r206 == {"name": "member_206", "jobids": ["72"], "state": "COMPLETED",
                    "num_res_blocks": 16, "steps": 100000, "knee": "learned",
                    "submitted_at": "2026-10-08T00:00:00Z", "ended_at": "2026-10-08T03:00:00",
                    "partition": "gpu", "finished": True, "pullable": True,
                    "registered": False}
    assert r209["jobids"] == ["74", "73"] and r209["steps"] == 500000
    assert r209["submitted_at"] == "2026-10-10T00:00:00Z" and r209["finished"] is True
    assert r209["pullable"] is True                       # the continue COMPLETED
    assert r211["registered"] is True and r211["pullable"] is True
    assert r218["state"] is None and r218["finished"] is False and r218["pullable"] is False
    # an OOM job is final but leaves no checkpoint: not offered for a pull
    assert r220["finished"] is True and r220["pullable"] is False
    # once 211 is on disk with a checkpoint it is a local model, not a FASRC row
    _member(base, 211, origin=LEARNED)
    assert "member_211" not in [r["name"] for r in um.fasrc_universal_rows()]


# ---- payload ------------------------------------------------------------------ #

def test_payload_answers_on_an_empty_ensemble(env):
    p = um.universal_payload()
    assert p["available"] is False and p["models"] == [] and p["fasrc"] == []
    assert p["identity"] is None and p["production"] is None and p["production_model"] is None
    assert p["production_comparable"] is False
    assert p["knees"] == list(KNEE_GRID_E) and p["bands"] == list(BANDS)
    assert p["integration"] == {"from_e": 0.1, "to_e": 10000.0}
    assert not os.path.exists(os.path.join(str(env), "vis", "ensemble", "starfull", "universal"))


def _world(env):
    """196 (active, fixed knee), 211 (registered universal, learned knee),
    170 (active, single knee), 150 (archived: hours from its zip) and a scored
    store."""
    base = locations.ensemble_dir()
    er.add_universal_entry(base, "211")                 # registered BEFORE its dir lands
    _member(base, 170, rows=[(1000, T0, 3600.0, False), (2000, T0 + 3600, 3600.0, False)])
    _member(base, 196, origin=FIXED, rows=[(1000, T0, 3600.0, False)])
    d211 = _member(base, 211, origin=LEARNED,
                   rows=[(2000, T0, 3600.0, False), (4000, T0 + 3600, 3600.0, False),
                         (4000, T0 + 7200, 1800.0, False)])
    _member(base, 150)
    er.load_registry(base)
    er.archive_member_entry(base, "member_150", zip_path="models/ensemble-member-150.zip",
                            commit=None)
    shutil.rmtree(os.path.join(base, "member_150"))
    models = os.path.join(str(env), "tracking", "current", "models")
    os.makedirs(models)
    with zipfile.ZipFile(os.path.join(models, "ensemble-member-150.zip"), "w") as zf:
        zf.writestr("training_log.csv", _log_text([(1000, T0, 1800.0, False)]))
    reg = er.load_registry(base)
    assert reg["active"] == ["member_170", "member_196"] and reg["universal"] == ["member_211"]

    _job("80", ["member_196"], spec=[SPEC_FIXED], submitted="2026-09-24T00:00:00Z")
    _job("81", ["member_211"], spec=[SPEC_LEARNED], submitted="2026-10-10T00:00:00Z")
    _job("82", ["member_211"], mode="continue", partition="gpu_test",
         submitted="2026-10-11T00:00:00Z")
    _job("83", ["member_218"], spec=[SPEC_LEARNED], state="RUNNING", ended="",
         submitted="2026-10-13T00:00:00Z")

    regime = _regime(env)
    identity = {"records_fp": "fp", "subset": "test", "indices": [0, 1],
                "target_psf_fwhm_arcsec": 0.066, "knees": list(KNEE_GRID_E)}
    store = os.path.join(regime, "universal")
    os.makedirs(store)
    with open(os.path.join(store, "index.json"), "w") as f:
        json.dump({"schema": 1, "identity": identity, "models": {
            "member_211": {"fingerprint": member_fingerprint(d211),
                           "integrated": [61, 62, 62, 63], "mean": 62.0, "n_fields": 2,
                           "scored_at": "2026-10-13T00:00:00+00:00", "seconds": 9.0,
                           "learned_knees": [5.0, 6.0, 7.0, 8.0], "served_step": 3000},
            "member_196": {"fingerprint": "ckpt-1:1:1", "integrated": [59, 60, 60, 61],
                           "mean": 60.0, "n_fields": 2, "scored_at": "2026-10-01T00:00:00+00:00",
                           "seconds": 9.0, "learned_knees": None, "served_step": 1000}}}, f)
    curves = np.full((2, len(KNEE_GRID_E), 4), 62.0)
    np.savez(os.path.join(store, "member_211.npz"), fields=np.array([0, 1]),
             knees=np.array(KNEE_GRID_E), curves=curves)
    return base, regime, d211


def test_payload_joins_models_scores_and_hardware(env):
    base, _regime, _d211 = _world(env)
    p = um.universal_payload()
    assert p["available"] is True
    assert p["identity"]["indices"] == [0, 1]
    # only registered universal models: the active member 196 (universal by
    # recipe) and the single-knee 170 are no rows
    (m211,) = p["models"]
    assert m211["name"] == "member_211" and m211["spec"] == "universal:member_211"
    assert m211["class"] == "universal"
    assert m211["knee"] == "learned" and m211["output_knee"] is None
    assert m211["learned_knees"] == [5.0, 6.0, 7.0, 8.0] and m211["served_step"] == 3000
    assert m211["score"] == {"integrated": [61.0, 62.0, 62.0, 63.0], "mean": 62.0, "n_fields": 2,
                             "stale": False, "scored_at": "2026-10-13T00:00:00+00:00"}
    assert m211["train_hours"] == pytest.approx(2.5) and m211["train_rows"] == 3
    assert m211["steps"] == 4000 and m211["jit_compile"] and m211["mixed_precision"]
    assert m211["hardware"]["label"] == "mixed" and m211["hardware"]["jobs"] == ["82", "81"]
    assert m211["fingerprint"].startswith("ckpt-5:3:")
    assert [r["name"] for r in p["fasrc"]] == ["member_218"]
    # no universal production: nothing to compare with
    assert p["production"] is None and p["production_model"] is None
    assert p["production_comparable"] is False and m211["vs_production_db"] is None
    assert any("no universal model is production" in n for n in p["notes"])

    er.set_production(base, "211")
    p = um.universal_payload()
    assert p["production"] == {"integrated": [61.0, 62.0, 62.0, 63.0], "mean": 62.0,
                               "stale": False, "model": "member_211"}
    assert p["production_model"] == "member_211" and p["production_comparable"] is True
    assert p["models"][0]["vs_production_db"] == pytest.approx(0.0)
    assert not any("no universal model is production" in n for n in p["notes"])


def test_vs_production_compares_with_the_production_models_own_score(env):
    base, regime, _d211 = _world(env)
    er.add_universal_entry(base, "212")                 # registered BEFORE its dir lands
    d212 = _member(base, 212, origin=FIXED, rows=[(1000, T0, 3600.0, False)])
    path = os.path.join(regime, "universal", "index.json")
    index = json.load(open(path))
    index["models"]["member_212"] = {"fingerprint": member_fingerprint(d212),
                                     "integrated": [59, 60, 60, 61], "mean": 60.0, "n_fields": 2,
                                     "scored_at": "2026-10-01T00:00:00+00:00", "seconds": 9.0,
                                     "learned_knees": None, "served_step": 1000}
    json.dump(index, open(path, "w"))
    er.set_production(base, "211")
    rows = {m["name"]: m for m in um.universal_payload()["models"]}
    assert list(rows) == ["member_211", "member_212"]
    assert rows["member_212"]["vs_production_db"] == pytest.approx(-2.0)
    assert rows["member_212"]["knee"] == "fixed" and rows["member_212"]["output_knee"] == 10.0
    # production not scored yet: no reference, nothing comparable
    del index["models"]["member_211"]
    json.dump(index, open(path, "w"))
    p = um.universal_payload()
    assert p["production"] is None and p["production_model"] == "member_211"
    assert p["production_comparable"] is False
    assert all(m["vs_production_db"] is None for m in p["models"])


def test_payload_flags_stale_scores_when_the_test_fields_change(env, monkeypatch):
    base, regime, _d211 = _world(env)
    er.set_production(base, "211")
    monkeypatch.setattr(score_store, "N_FIELDS", 3)
    p = um.universal_payload()
    m211 = next(m for m in p["models"] if m["name"] == "member_211")
    assert m211["score"]["stale"] is True
    assert p["production"]["stale"] is True           # production's own score, on the old fields
    assert any("stale" in n for n in p["notes"])


def test_the_panel_lists_only_models_from_the_first_model_on(env, monkeypatch):
    """PANEL_FIRST_MODEL (257): older universal models stay registered and
    resolvable but leave the payload, the FASRC rows and the score job's set."""
    base = locations.ensemble_dir()
    for n in (211, 257, 260):
        er.add_universal_entry(base, str(n))
        _member(base, n, origin=LEARNED)
    _member(base, 196, origin=FIXED)                  # an active member, universal by recipe
    er.load_registry(base)
    _job("90", ["member_230"], spec=[SPEC_LEARNED])
    _job("91", ["member_261"], spec=[SPEC_LEARNED])
    assert list(panel.universal_targets(base)) == ["member_211", "member_257", "member_260"]
    monkeypatch.setattr(panel, "PANEL_FIRST_MODEL", 257)
    assert list(panel.universal_targets(base)) == ["member_257", "member_260"]
    assert panel.universal_targets(base)["member_257"] == os.path.join(base, "member_257")
    p = um.universal_payload()
    assert [m["name"] for m in p["models"]] == ["member_257", "member_260"]
    assert [r["name"] for r in p["fasrc"]] == ["member_261"]
    with pytest.raises(RuntimeError, match="member_211"):
        um.job_universal_score(_Cap(), members=["211"])
    # a registered model below the cutoff that is not on disk is no "pull again" note
    er.add_universal_entry(base, "240")
    assert not any("member_240" in n for n in um.universal_payload()["notes"])


def test_members_payload_and_member_detail_serve_registered_universal_models(env):
    base, _regime_dir, d211 = _world(env)
    payload = model_table.members_payload()
    assert payload["universal"] == ["member_211"]
    assert [r["name"] for r in payload["members"]] == ["member_170", "member_196"]
    d = model_table.member_detail("211")
    assert d["class"] == "universal" and d["universal"] is True and d["active"] is False
    row = d["row"]
    assert row["class"] == "universal" and row["name"] == "member_211"
    assert row["knee_integrated"]["mean"] == pytest.approx(62.0) and row["score_stale"] is False
    assert d["curves"]["psnr"]
    knee = d["knee"]
    (own,) = knee["models"]
    assert own["label"] == "211·psnr" and own["integrated"] == [62.0] * 4
    assert model_table.member_detail("196")["class"] == "member"
    assert model_table.member_detail("196")["universal"] is False      # an ensemble member
    _member(base, 211, origin=LEARNED, ckpt="ckpt-9")
    assert model_table.member_detail("211")["row"]["score_stale"] is True
    # registered but not pulled yet: the inspector opens, without a row
    er.add_universal_entry(base, "230")
    pending = model_table.member_detail("230")
    assert pending["class"] == "universal" and pending["row"] is None
    assert any("member_230" in n for n in um.universal_payload()["notes"])


# ---- score job ---------------------------------------------------------------- #

class _FakeNetwork:
    """SR = nearest-neighbor ×2 of the LR, scaled per model (``SCALE``): 211 perfect, 196 10 % bright."""

    SCALE = {"211·psnr": 1.0, "196·psnr": 1.1}
    made: list[str] = []

    def __init__(self, label, folder):
        self.made.append(label)
        self.fingerprint = er.member_fingerprint(folder)
        self.scale = self.SCALE[label]

    def super_resolve(self, lr):
        return np.repeat(np.repeat(np.asarray(lr, np.float32), 2, axis=0), 2, axis=1) * self.scale


def _records(env, monkeypatch, *, fp="fp", size=4):
    rng = np.random.default_rng(3)
    lrs = {i: rng.exponential(100.0, (size, size, 4)).astype(np.float32) for i in (0, 1, 2)}
    hrs = {i: np.repeat(np.repeat(lr, 2, axis=0), 2, axis=1) for i, lr in lrs.items()}
    records = os.path.join(str(env), "records")
    os.makedirs(records, exist_ok=True)

    def read(path, num_images=None):
        source = hrs if "hr_test" in path else lrs
        return [SimpleNamespace(index=i, data=source[i], pixel_scale_arcsec=0.1)
                for i in sorted(source)][:num_images]

    monkeypatch.setattr(fasrc_cache, "records_local_dir", lambda: records)
    monkeypatch.setattr(score_store, "test_records_fingerprint", lambda _dir: fp)
    monkeypatch.setattr(scoring, "ImageSet", SimpleNamespace(read=read))
    monkeypatch.setattr(scoring, "tfrecord_path", lambda d, name: os.path.join(d, name))
    _FakeNetwork.made = []
    monkeypatch.setattr(networks, "StoredNetwork", _FakeNetwork)
    monkeypatch.setattr(scoring, "infer_checkpoint_learned_output_knee",
                        lambda d: (5.0, 6.0, 7.0, 8.0) if d.endswith("211") else None)
    monkeypatch.setattr(scoring, "checkpoint_step", lambda d: 3000)
    return lrs, hrs


def _expected(lrs, hrs, scale, fields=(0, 1)):
    curves = []
    for i in fields:
        sr = np.repeat(np.repeat(lrs[i], 2, axis=0), 2, axis=1) * scale
        truth = blur_target_array(hrs[i], Config.TARGET_PSF_FWHM_ARCSEC, pixel_scale_arcsec=0.1)
        curves.append(knee_psnr(sr, truth, truth_asinh=stretched_truth(truth)))
    return integrated_psnr(np.mean(curves, axis=0))


def _score_world(env):
    """170 (active, single knee), 196 and 211 (registered universal models)."""
    base = locations.ensemble_dir()
    er.add_universal_entry(base, "196")
    er.add_universal_entry(base, "211")
    _member(base, 170)
    _member(base, 196, origin=FIXED)
    _member(base, 211, origin=LEARNED)
    return base, _regime(env)


def test_score_job_scores_with_the_leaderboard_metric_into_its_own_store(env, monkeypatch):
    base, regime = _score_world(env)
    lrs, hrs = _records(env, monkeypatch)
    cap = _Cap()
    out = um.job_universal_score(cap)
    assert out["scored"] == ["member_196", "member_211"] and out["reused"] == []
    assert out["failed"] == {} and out["identity"]["indices"] == [0, 1]
    assert _FakeNetwork.made == ["196·psnr", "211·psnr"]
    index = score_store.read_scores()
    assert index["identity"] == {"records_fp": "fp", "subset": "test", "indices": [0, 1],
                                 "target_psf_fwhm_arcsec": 0.066, "knees": list(KNEE_GRID_E)}
    e211 = index["models"]["member_211"]
    np.testing.assert_allclose(e211["integrated"], _expected(lrs, hrs, 1.0), atol=1e-4)
    np.testing.assert_allclose(index["models"]["member_196"]["integrated"],
                               _expected(lrs, hrs, 1.1), atol=1e-4)
    assert e211["learned_knees"] == [5.0, 6.0, 7.0, 8.0] and e211["served_step"] == 3000
    # the training the scored checkpoint had, recorded at scoring time
    assert e211["scored_hours"] == pytest.approx(1.0) and e211["scored_steps"] == 2000
    assert index["models"]["member_196"]["learned_knees"] is None
    assert e211["fingerprint"] == member_fingerprint(os.path.join(base, "member_211"))
    assert e211["n_fields"] == 2
    with np.load(os.path.join(regime, "universal", "member_211.npz")) as data:
        assert data["fields"].tolist() == [0, 1] and data["curves"].shape == (2, 21, 4)
    # never a cube bucket
    assert not os.path.exists(os.path.join(regime, "cubes"))
    assert ("member_211: field 2/2" in [t[2] for t in cap.ticks if len(t) > 2])

    again = um.job_universal_score(_Cap())
    assert again["scored"] == [] and again["reused"] == ["member_196", "member_211"]
    assert len(_FakeNetwork.made) == 2                       # nothing reloaded
    forced = um.job_universal_score(_Cap(), members=["211"], force=True)
    assert forced["scored"] == ["member_211"] and forced["reused"] == []
    with pytest.raises(RuntimeError, match="member_170"):
        um.job_universal_score(_Cap(), members=["170"])


def test_score_job_voids_scores_made_on_other_records(env, monkeypatch):
    _base, regime = _score_world(env)
    _records(env, monkeypatch)
    um.job_universal_score(_Cap(), members=["196"])
    assert set(score_store.read_scores()["models"]) == {"member_196"}
    _records(env, monkeypatch, fp="regenerated")
    out = um.job_universal_score(_Cap(), members=["211"])
    assert out["scored"] == ["member_211"]
    index = score_store.read_scores()
    assert set(index["models"]) == {"member_211"} and index["identity"]["records_fp"] == "regenerated"
    assert not os.path.exists(os.path.join(regime, "universal", "member_196.npz"))


def test_score_job_needs_the_test_records(env):
    _score_world(env)
    with pytest.raises(RuntimeError, match="records"):
        um.job_universal_score(_Cap())


def test_a_stale_score_keeps_where_it_was_made(env, monkeypatch):
    """Scored at 2000 steps / 1 h; continued to 4000 steps / 2 h since: the
    row's train_hours/steps move on, scored_hours/scored_steps and
    served_step stay where the score was made."""
    base, _regime = _score_world(env)
    _records(env, monkeypatch)
    um.job_universal_score(_Cap(), members=["211"])
    _member(base, 211, origin=LEARNED, ckpt="ckpt-9",
            rows=[(1000, T0, 1800.0, False), (2000, T0 + 1800, 1800.0, False),
                  (3000, T0 + 3600, 1800.0, False), (4000, T0 + 5400, 1800.0, False)])
    row = next(m for m in um.universal_payload()["models"] if m["name"] == "member_211")
    assert row["score"]["stale"] is True
    assert row["train_hours"] == pytest.approx(2.0) and row["steps"] == 4000
    assert row["scored_hours"] == pytest.approx(1.0) and row["scored_steps"] == 2000
    assert row["served_step"] == 3000


# ---- spectra (Models › Spectra) ------------------------------------------------ #

def test_the_score_job_writes_each_models_spectra_next_to_its_curves(env, monkeypatch):
    """96-px LR → 192-px SR: one 128-px radial window after the 32-px border."""
    base, regime = _score_world(env)
    _records(env, monkeypatch, size=96)
    out = um.job_universal_score(_Cap())
    assert out["spectra"] == ["member_196", "member_211"]
    record = score_store.read_spectra("member_211")
    assert os.path.isfile(os.path.join(regime, "universal", "member_211.spectra.json"))
    assert record["available"] is True and record["n_fields"] == 2
    assert record["fingerprint"] == member_fingerprint(os.path.join(base, "member_211"))
    assert record["identity"] == score_store.read_scores()["identity"]
    assert record["served_step"] == 3000 and record["bands"] == list(BANDS)
    coherence = np.array(record["radial"]["coherence"], float)
    assert coherence.shape == (4, 63) and np.all(coherence[:, :8] > 0.9)
    assert len(record["map"]["values"]) == 4 and len(record["map"]["values"][0]) == 64

    payload = us.spectra_payload()
    assert payload["records_local"] is True and payload["missing"] == []
    assert payload["period_bands"] == [[2, 3], [3, 6], [6, 12], [12, 21], [21, 42]]
    assert len(payload["angle_deg"]) == 36 and len(payload["period_px"]) == 63
    assert np.array(payload["truth_power"], float).shape == (4, 63)
    rows = {m["name"]: m for m in payload["models"]}
    assert list(rows) == ["member_196", "member_211"]
    row = rows["member_211"]
    assert row["status"] == "current" and row["number"] == 211 and row["depth"] == 16
    assert row["knees"] == KNEES6 and row["isotropy_penalty"] == 0.0 and row["steps"] == 3000
    assert row["mean_psnr"] == score_store.read_scores()["models"]["member_211"]["mean"]
    assert set(row["radial"]) == {"power_sr", "coherence", "transfer"}
    assert "map" not in row and set(row["angular"]) == {"2-3", "3-6", "6-12", "12-21"}

    detail = us.spectra_map_payload("member_211")
    assert detail["name"] == "member_211" and detail["status"] == "current"
    assert detail["map"]["k"][0] == -32 and detail["map"]["period_lines_px"] == [21, 3]
    assert us.spectra_map_payload("member_170") is None          # not universal

    # a new checkpoint makes them stale
    _member(base, 211, origin=LEARNED, ckpt="ckpt-9")
    assert {m["name"]: m["status"] for m in us.spectra_payload()["models"]} == {
        "member_196": "current", "member_211": "stale"}


def test_spectra_rerun_a_model_whose_score_is_current_only_when_asked(env, monkeypatch):
    _base, regime = _score_world(env)
    _records(env, monkeypatch, size=96)
    um.job_universal_score(_Cap())
    os.remove(os.path.join(regime, "universal", "member_196.spectra.json"))
    assert {m["name"]: m["status"] for m in us.spectra_payload()["models"]} == {
        "member_196": "missing", "member_211": "current"}
    assert us.spectra_payload()["missing"] == ["member_196"]
    assert us.spectra_map_payload("member_196") is None
    plain = um.job_universal_score(_Cap())
    assert plain["scored"] == [] and plain["spectra"] == []
    asked = um.job_universal_score(_Cap(), spectra=True)
    assert asked["scored"] == ["member_196"] and asked["spectra"] == ["member_196"]
    assert asked["reused"] == ["member_211"]
    assert score_store.read_spectra("member_196")["available"] is True


def test_spectra_of_fields_smaller_than_the_windows_say_why(env, monkeypatch):
    _score_world(env)
    _records(env, monkeypatch)                                    # 8-px SR
    um.job_universal_score(_Cap(), members=["211"])
    row = next(m for m in us.spectra_payload()["models"] if m["name"] == "member_211")
    assert row["status"] == "current" and row["radial"] is None and row["angular"] is None
    assert "smaller than" in row["reason"]
    assert us.spectra_map_payload("member_211") is None


def test_the_spectra_payload_answers_on_an_empty_ensemble(env):
    payload = us.spectra_payload()
    assert payload["models"] == [] and payload["truth_power"] is None
    assert payload["records_local"] is False and payload["schema"] == 1
    assert any("not local" in note for note in payload["notes"])


def test_score_job_without_test_records_succeeds_when_every_score_is_current(env, monkeypatch):
    """Every model scored (records present then), the records gone since:
    nothing needs a score, so the job succeeds and leaves the scores as they
    are."""
    _base, regime = _score_world(env)
    _records(env, monkeypatch)
    um.job_universal_score(_Cap())
    monkeypatch.setattr(score_store, "test_records_fingerprint", lambda _dir: None)
    out = um.job_universal_score(_Cap())
    assert out["scored"] == [] and out["reused"] == ["member_196", "member_211"]
    assert out["failed"] == {}
    assert set(score_store.read_scores()["models"]) == {"member_196", "member_211"}


def test_score_job_with_nothing_to_score(env):
    out = um.job_universal_score(_Cap())               # no universal model, no records
    assert out == {"scored": [], "reused": [], "failed": {}, "identity": None, "spectra": []}


# ---- pull job ----------------------------------------------------------------- #

class _PullSSH:
    """FASRC stand-in: ``origins`` = the remote member dirs with a checkpoint
    (name → origin.json), ``no_checkpoint`` = dirs with an origin.json but no
    checkpoint; ``rsync`` = what a pull of a name does (default: lands the
    model with a checkpoint)."""

    def __init__(self, base, origins, *, no_checkpoint=None, rsync=None):
        self.base = base
        self.origins = origins
        self.no_checkpoint = no_checkpoint or {}
        self.rsync = rsync or {}
        self.rsyncs: list[tuple[str, str]] = []
        self.registered_at_rsync: list[tuple[list, list]] = []

    def is_connected(self):
        return True

    def run(self, cmd, timeout=None):
        for name, origin in {**self.origins, **self.no_checkpoint}.items():
            if f"/{name}/checkpoint" in cmd and f"/{name}/origin.json" in cmd:
                head = model_pull._CKPT_YES if name in self.origins else model_pull._CKPT_NO
                return 0, f"{head}\n{json.dumps(origin)}", ""
        return 1, f"{model_pull._CKPT_NO}\n", "cat: No such file or directory"

    def rsync_pull(self, remote, local, extra_args=None, timeout=600):
        reg = er.load_registry(self.base)                 # what a page load would do
        self.registered_at_rsync.append((list(reg["universal"]), list(reg["active"])))
        self.rsyncs.append((remote, local))
        name = os.path.basename(local.rstrip("/"))
        action = self.rsync.get(name)
        if action is not None:
            return action(local)
        _member(self.base, int(name.removeprefix("member_")), origin=LEARNED, ckpt="ckpt-9")
        with open(os.path.join(local, "ckpt-1.data-00000-of-00001"), "wb") as f:
            f.write(b"orphan")                            # an old generation: pruned
        return 0, "", ""


def _pull_env(env, monkeypatch, ssh):
    monkeypatch.setattr(model_pull, "remote_ensemble_dir", lambda *_a: "/remote/ensemble")
    monkeypatch.setattr(STATE, "ssh", ssh)


def test_pull_registers_before_the_rsync_and_never_activates(env, monkeypatch):
    base = locations.ensemble_dir()
    _member(base, 196, origin=FIXED)
    _member(base, 150)
    er.load_registry(base)
    er.archive_member_entry(base, "member_150", zip_path="models/z.zip", commit=None)
    ssh = _PullSSH(base, {"member_211": LEARNED, "member_197": {"asinh_knees": KNEES6}})
    _pull_env(env, monkeypatch, ssh)
    out = model_pull.job_universal_pull(_Cap(), members=["211", "196", "150", "bad!", "197", "212", "211"])
    assert out["pulled"] == ["member_211"]
    assert set(out["refused"]) == {"member_196", "member_150", "bad!", "member_197", "member_212"}
    assert "registered POLISH network" in out["refused"]["member_196"]
    assert "tombstoned" in out["refused"]["member_150"]
    assert "not a EuclidPOLISH network" in out["refused"]["member_197"]
    assert "no checkpoint on FASRC" in out["refused"]["member_212"]    # no remote dir
    assert ssh.rsyncs == [("/remote/ensemble/member_211/", os.path.join(base, "member_211"))]
    # registered before its rsync, so the bootstrap never made it active
    assert ssh.registered_at_rsync == [(["member_211"], ["member_196"])]
    reg = er.load_registry(base)
    assert reg["universal"] == ["member_211"] and "member_211" not in reg["active"]
    assert not os.path.exists(os.path.join(base, "member_211", "ckpt-1.data-00000-of-00001"))
    assert "member_211" in panel.universal_targets(base)
    assert purge_requests.read_pending()["reasons"] == ["pulled universal member_211"]


def test_pull_refuses_a_remote_dir_without_a_checkpoint_before_registering(env, monkeypatch):
    """A job that ended (OOM, cancelled) before its first save leaves an
    origin.json but no checkpoint: refused, nothing registered or rsynced."""
    base = locations.ensemble_dir()
    ssh = _PullSSH(base, {}, no_checkpoint={"member_240": LEARNED})
    _pull_env(env, monkeypatch, ssh)
    out = model_pull.job_universal_pull(_Cap(), members=["240"])
    assert out == {"pulled": [], "refused": {"member_240": out["refused"]["member_240"]}}
    assert "no checkpoint on FASRC" in out["refused"]["member_240"]
    assert ssh.rsyncs == [] and er.load_registry(base)["universal"] == []


def test_a_failed_rsync_rolls_back_the_registration_and_the_next_name_still_pulls(
        env, monkeypatch):
    base = locations.ensemble_dir()

    def partial(local):                     # the manifest landed, the weights did not
        os.makedirs(local, exist_ok=True)
        with open(os.path.join(local, "checkpoint"), "w") as f:
            f.write('model_checkpoint_path: "ckpt-9"\n')
        return 255, "", "connection reset"

    def dies(local):
        os.makedirs(local, exist_ok=True)
        with open(os.path.join(local, "checkpoint"), "w") as f:
            f.write('model_checkpoint_path: "ckpt-9"\n')
        raise subprocess.TimeoutExpired("rsync", 3600)

    ssh = _PullSSH(base, {"member_211": LEARNED, "member_212": LEARNED, "member_213": LEARNED},
                   rsync={"member_211": partial, "member_212": dies})
    _pull_env(env, monkeypatch, ssh)
    out = model_pull.job_universal_pull(_Cap(), members=["211", "212", "213"])
    assert out["pulled"] == ["member_213"]
    assert "no loadable checkpoint" in out["refused"]["member_211"]
    assert "not registered" in out["refused"]["member_211"]
    assert "TimeoutExpired" in out["refused"]["member_212"]
    reg = er.load_registry(base)
    # the partial dirs this pull created are gone, so nothing is bootstrapped
    assert reg["universal"] == ["member_213"] and reg["active"] == []
    assert not os.path.exists(os.path.join(base, "member_211"))
    assert not os.path.exists(os.path.join(base, "member_212"))


def test_a_failed_refresh_of_a_registered_model_keeps_its_registration(env, monkeypatch):
    """A registered model whose dir is gone (a failed pull, the mirror) is
    pulled again from its FASRC row; when that fails too it stays
    registered, its partial dir is removed, and it is still offered."""
    base = locations.ensemble_dir()
    er.add_universal_entry(base, "211")             # registered, its dir removed
    _job("81", ["member_211"], spec=[SPEC_LEARNED])
    assert [(r["name"], r["registered"]) for r in um.fasrc_universal_rows()] == [
        ("member_211", True)]

    def partial(local):
        os.makedirs(local, exist_ok=True)
        with open(os.path.join(local, "checkpoint"), "w") as f:
            f.write('model_checkpoint_path: "ckpt-9"\n')
        return 255, "", "boom"

    ssh = _PullSSH(base, {"member_211": LEARNED}, rsync={"member_211": partial})
    _pull_env(env, monkeypatch, ssh)
    out = model_pull.job_universal_pull(_Cap(), members=["211"])
    assert "stays registered" in out["refused"]["member_211"]
    assert er.load_registry(base)["universal"] == ["member_211"]
    assert not os.path.exists(os.path.join(base, "member_211"))
    assert [r["name"] for r in um.fasrc_universal_rows()] == ["member_211"]


def test_the_remote_probe_command_reads_the_checkpoint_and_origin_in_one_call(tmp_path):
    """The shell line really run on FASRC, run here by sh."""
    class _LocalSSH:
        def run(self, cmd, timeout=None):
            done = subprocess.run(["sh", "-c", cmd], capture_output=True, text=True, check=False)
            return done.returncode, done.stdout, done.stderr

    root = tmp_path / "remote ensemble"            # a space: the paths are quoted
    for name, files in (("member_01", {"checkpoint": "x", "origin.json": json.dumps(LEARNED)}),
                        ("member_02", {"ckpt-3.index": "x", "origin.json": json.dumps(FIXED)}),
                        ("member_03", {"origin.json": json.dumps(LEARNED)}),
                        ("member_04", {"checkpoint": "x"}),
                        ("member_05", {"checkpoint": "x", "origin.json": "{not json"})):
        (root / name).mkdir(parents=True)
        for fn, text in files.items():
            (root / name / fn).write_text(text)
    ssh = _LocalSSH()
    assert model_pull._remote_probe(ssh, str(root), "member_01") == (LEARNED, "")
    assert model_pull._remote_probe(ssh, str(root), "member_02") == (FIXED, "")
    assert "no checkpoint on FASRC" in model_pull._remote_probe(ssh, str(root), "member_03")[1]
    assert "no origin.json" in model_pull._remote_probe(ssh, str(root), "member_04")[1]
    assert "unreadable" in model_pull._remote_probe(ssh, str(root), "member_05")[1]
    assert "no checkpoint on FASRC" in model_pull._remote_probe(ssh, str(root), "member_06")[1]


def test_pull_needs_fasrc_and_names(env, monkeypatch):
    monkeypatch.setattr(STATE, "ssh", None)
    with pytest.raises(RuntimeError, match="not connected"):
        model_pull.job_universal_pull(_Cap(), members=["211"])
    with pytest.raises(RuntimeError, match="name the universal models"):
        model_pull.job_universal_pull(_Cap(), members=[])


# ---- archive / restore -------------------------------------------------------- #

def test_a_universal_model_archives_and_restores_as_a_universal_model(env, monkeypatch):
    default_store().create_campaign("universal archive")
    monkeypatch.setattr(STATE, "ssh", None)             # the FASRC delete is only flagged
    base = locations.ensemble_dir()
    er.add_universal_entry(base, "211")
    _member(base, 211, origin=LEARNED)
    _member(base, 170)
    er.load_registry(base)
    out = model_archive.job_archive_member(_Cap(), name="member_211")
    assert out["class"] == "universal"
    assert out["zip"] == "universal-member-211.zip"
    reg = er.load_registry(base)
    assert reg["universal"] == [] and reg["active"] == ["member_170"]
    assert reg["archived"][0]["class"] == "universal"
    assert not os.path.isdir(os.path.join(base, "member_211"))
    archived = model_table.member_detail("211")                    # a tombstone now
    assert archived["class"] == "universal" and archived["universal"] is False
    assert archived["active"] is False and archived["archived"]["class"] == "universal"
    restored = model_archive.job_restore_member(_Cap(), name="211")
    assert restored["member"] == "member_211"
    reg = er.load_registry(base)
    assert reg["universal"] == ["member_211"] and reg["active"] == ["member_170"]
    assert "member_211" in panel.universal_targets(base)


# ---- what a user needs to compare them ---------------------------------------- #

def _records_at(env, monkeypatch, stamp):
    records = os.path.join(str(env), "records")
    os.makedirs(records, exist_ok=True)
    path = os.path.join(records, "dirty_test.tfrecord")
    with open(path, "wb") as f:
        f.write(b"x")
    os.utime(path, (stamp, stamp))
    monkeypatch.setattr(fasrc_cache, "records_local_dir", lambda: records)


def test_payload_says_what_the_test_fields_predate(env, monkeypatch):
    _records_at(env, monkeypatch, T0)
    ticks = {"galaxy_item": "predates", "star_item": "current"}
    for name, state in ticks.items():
        monkeypatch.setattr(realism_overview, name, lambda *a, _n=name, _s=state:
                            {"id": "galaxy-model" if _n == "galaxy_item" else "star-prior",
                             "records": {"state": _s}})
    monkeypatch.setattr(realism_overview, "noise_model_item",
                        lambda: {"id": "noise-model", "records": {"state": "predates"}})
    fields = um.universal_payload()["test_fields"]
    assert fields["predates"] == ["galaxy model", "noise model"]
    assert fields["generated_at"] == realism_overview.records_tick(None, T0, "x")["records_at"]


def test_payload_without_local_records_dates_nothing(env):
    assert um.universal_payload()["test_fields"] == {"generated_at": None, "predates": []}


def test_rows_say_their_noise_model_and_what_they_forked_from(env):
    base, _regime_dir, _d211 = _world(env)
    for n, origin in ((212, {**FIXED, "forked_from": "member_211·psnr", "noise_model": "median-v6"}),
                      (213, {**FIXED, "forked_from": "member_999·psnr"})):
        er.add_universal_entry(base, str(n))
        _member(base, n, origin=origin, rows=[(1000, T0, 3600.0, False)])
    rows = {m["name"]: m for m in um.universal_payload()["models"]}
    assert rows["member_211"]["noise_model"] is None and rows["member_211"]["forked_from"] is None
    assert rows["member_212"]["noise_model"] == "median-v6"
    assert rows["member_212"]["forked_from"] == {"id": "member_211", "hours": pytest.approx(2.5)}
    assert rows["member_213"]["forked_from"] == {"id": "member_999", "hours": None}


def test_payload_lists_the_local_milestones_without_a_score(env, monkeypatch):
    monkeypatch.setattr(Config, "EUCLID_INFERENCE_DIR", str(env / "inference"))
    for step in (200000, 500000, 1000000):
        folder = milestones.local_root() / "member_212" / "milestones" / milestones.step_dirname(step)
        folder.mkdir(parents=True)
        (folder / "checkpoint").write_text('model_checkpoint_path: "ckpt-1"\n')
        (folder / "ckpt-1.index").write_text("x")
        (folder / "ckpt-1.data-00000-of-00001").write_text("x")
    scores = milestone_scores.scores_dir()
    scores.mkdir(parents=True)
    (scores / "member_212.json").write_text(json.dumps({"identity": None, "steps": {"500000": {}}}))
    spec = "milestone:member_212@"
    assert um.universal_payload()["unscored"] == [
        {"spec": spec + "200000", "model_id": "member_212", "step": 200000, "final": False},
        {"spec": spec + "1000000", "model_id": "member_212", "step": 1000000, "final": True}]


def test_the_milestone_that_is_the_scored_checkpoint_is_not_listed_as_unscored(env, monkeypatch):
    scored = [{"name": "member_212", "served_step": 1_000_000, "score": {"stale": False}},
              {"name": "member_213", "served_step": 500_000, "score": {"stale": True}},
              {"name": "member_214", "served_step": None, "score": None}]
    found = [{"model_id": name, "step": step} for name, step in (
        ("member_212", 500_000), ("member_212", 1_000_000), ("member_213", 500_000),
        ("member_214", 500_000))]
    monkeypatch.setattr(console_milestones, "unscored", lambda: found)
    assert um.unscored_milestones(scored) == [found[0], found[2], found[3]]
