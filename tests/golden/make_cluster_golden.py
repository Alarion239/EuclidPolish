"""Golden record of the console's cluster side, stored in ``cluster.json``.

``routes``
    Every address of the console with its methods, endpoint name and whether it needs the cluster.
``scripts``
    For a set of forms of every step: the ``#SBATCH`` lines, the command, the file names, the recorded
    parameters, the files staged beside the script, and the SHA-256 of the whole job script.
``answers``
    What the cluster, notebook and record pages are answered, and the commands sent over a fake SSH session.

Nothing here opens a connection. Rewrite the reference with ``python -m tests.golden.make_cluster_golden``, and
only when a change is intended.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

os.environ.setdefault("EUCLID_POLISH_DISABLE_AUTO_SSH", "1")

from euclid_polish.config import Config
from euclid_polish.observability import JobLog, JobRecord
from euclid_polish.tng import selection
from euclid_polish.tracking import store, timetravel
from euclid_polish.web import (
    fasrc_config,
    fasrc_fetcher,
    fasrc_jobs,
    fasrc_mirror,
    fasrc_queue,
    git_ops,
    job_config,
    remote,
)
from euclid_polish.web.app import create_app
from euclid_polish.web.fasrc_pipeline import REGISTRY as STEPS
from euclid_polish.web.fasrc_pipeline import StepResources
from euclid_polish.web.helpers import population_calibration
from euclid_polish.web.jobs import REGISTRY as JOBS

REFERENCE = Path(__file__).with_name("cluster.json")
NOW = 1_790_000_000.0
STAMP = "20260921-141320"

#: A galaxy and a star population small enough to read, with the fields the steps use.
GALAXIES = {"fingerprint": "g" * 64, "generation": {"surface_density_arcmin2": 372.83171874512345}, "valid": True}
STARS = {"fingerprint": "s" * 64, "population": {"density_arcmin2": 3.25, "magnitude_slope": 0.25}}

TRAIN = {"steps": "200000", "count": "2", "base_seed": "7"}
#: step → forms. Every form is completed the way a submission completes it.
FORMS: dict[str, tuple[dict[str, str], ...]] = {
    "vis_noise_sample": ({}, {"n_clusters": "3", "samples_per_cluster": "2", "vis_pixels": "512", "workers": "4",
                              "seed": "5", "source_release": "DR1", "star_support_csv": "a b.csv",
                              "sampling_manifest": "m.json", "output_dir": "/n/out", "regenerate_catalog": "Yes"}),
    "archive_field_sample": ({}, {"workers": "0", "regenerate_catalog": "1", "force_redownload": "on"},
                             {"workers": "3", "source_sampling_manifest": "s.json", "sampling_manifest": "m.json",
                              "output_dir": "o", "regenerate_catalog": "0"}),
    "euclid_query": ({}, {"num_stars": "", "magnitude_min": "", "magnitude_limit": " ", "snr_min": ""},
                     {"num_stars": "500", "magnitude_min": "17.5", "magnitude_limit": "20", "snr_min": "10"}),
    "euclid_verify_photometry": ({}, {"n": "10", "size": "128"}),
    "download_euclid_cutouts": ({}, {"workers": "3"}),
    "extract_euclid_psf": ({}, {"stars_per_psf": "100", "min_stars_per_psf": "20", "num_stars": "1000"}),
    "psf_rotation_pool": ({}, {"rotations": "4", "seed": "11", "crop": "129"}),
    "download_tng_skirt": ({}, {"workers": "40", "executor": "thread", "limit": "5", "keep_archive": "true",
                                "force": "TRUE"}),
    "measure_tng_radii": ({}, {"tng_dir": "/n/tng", "tng_properties": "p.csv", "tng_radius_manifest": "r.csv",
                               "tng_parameter_summary": "s.json"}),
    "tng_grid": ({}, {"band": "RGB", "downsample": "4", "mode": "most_massive", "temperature": "0"},
                 {"band": "Y", "downsample": "2", "mode": "smallest_radius", "temperature": "1"}),
    "tng_stack": ({}, {"band": "H", "galaxy_id": "42"}, {"mode": "biggest_radius", "temperature": "0.5"}),
    "poster_cutout": ({}, {"mode": "star", "seed": "3"}, {"mode": "lens", "image_size": "256"},
                      {"mode": "field", "image_size": "1024", "seed": "0"}),
    "synthetic_generate": ({}, {"force": "1", "onthefly_train": "yes"},
                           {"regenerate_splits": "Validate, test,test", "tng_dir": "/n/tng",
                            "tng_properties": "p.csv", "tng_radius_manifest": "r.csv"},
                           {"extra_flags": "--regenerate-splits=train --note 'a b'", "regenerate_splits": "train"},
                           {"force": "1", "regenerate_splits": "test"}, {"regenerate_splits": "all"}),
    "ensemble_train": (
        {}, TRAIN, {**TRAIN, "count": "1", "partition": "gpu_test", "time_limit": "12:00:00"},
        {**TRAIN, "partition": "gpu_test", "time_limit": "13:00:00"},
        {"mode": "continue", "members": "member_03, member_04,member_03", "array_max_parallel": "9"},
        {"mode": "continue", "members": "member_03", "continue_basis": "target", "target_steps": "900000"},
        {"mode": "continue"}, {"mode": "fork", "fork_from": "member_02", "fork_track": "loss"},
        {**TRAIN, "num_res_blocks": "8", "batch_size": "2", "evaluate_every": "500", "milestones": "1000, 2000",
         "loss": "l2", "noise_aug": "0.5", "bootstrap": "0.8", "asinh_knee": "10", "icnr": "1", "xla": "on",
         "bf16": "true", "starless": "1", "target_psf_fwhm_arcsec": "0.1", "array_max_parallel": "1"},
        {**TRAIN, "asinh_knees": "0.001,1,100", "output_knee": "0.1", "knee_loss": "balanced",
         "forward_onthefly": "1", "psf_subset": "64", "crops_per_field": "8", "hr_crop_size": "256",
         "psf_warp_prob": "0.5", "lr_peak": "0.0005"},
        {**TRAIN, "member_spec": '[{"loss":"l2"},{"forward_onthefly":true}]', "psf_subset": "0"},
        {**TRAIN, "member_spec": "{}"}, {**TRAIN, "asinh_knees": "-1"}, {**TRAIN, "milestones": "a"}),
}


def isolate(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point every store the cluster pages read at ``root`` and fix the clock, the seeds and the populations."""
    for name, value in (("DEFAULT_CHECKPOINT_DIR", root / "ckpt" / "wdsr"), ("TRACKING_DIR", root / "tracking"),
                        ("TIMETRAVEL_DIR", root / "timetravel")):
        monkeypatch.setattr(Config, name, str(value))
    monkeypatch.setattr(fasrc_jobs, "JOBLOG", JobLog(str(root / "jobs.csv")))
    monkeypatch.setattr(fasrc_jobs, "DB", fasrc_jobs.JobDB(path=str(root / "jobs.db")))
    monkeypatch.setattr(fasrc_queue, "QUEUE", fasrc_queue.JobQueue(path=str(root / "queue.json")))
    monkeypatch.setattr(fasrc_config, "CONFIG_PATH", str(root / "fasrc.json"))
    monkeypatch.setattr(fasrc_config, "CONFIG_DIR", str(root))
    monkeypatch.setattr(job_config, "CONFIG_PATH", str(root / "job_config.json"))
    monkeypatch.setattr(job_config, "CONFIG_DIR", str(root))
    fasrc_config.save(fasrc_config.FasrcConfig(
        ssh_user="t", repo_path="/n/repo", conda_env_path="/n/conda env", data_dir="/n/scratch/data",
        ckpt_dir="/n/scratch/ckpt/wdsr", local_ckpt_mirror=str(root / "mirror")))
    monkeypatch.setattr(time, "time", lambda: NOW)
    monkeypatch.setattr(time, "strftime", lambda *_args: STAMP)
    monkeypatch.setattr(secrets, "randbits", lambda bits: 12345 + bits)
    monkeypatch.setattr(population_calibration, "joint_galaxy_state", lambda: {"active": GALAXIES, "is_active": True})
    monkeypatch.setattr(population_calibration, "star_state", lambda: {"active": STARS, "is_active": True})
    monkeypatch.setattr(population_calibration, "active_star", lambda: STARS)
    monkeypatch.setattr(selection, "pick_by_mode", lambda mode, n, temperature: (
        [] if mode == "random" else [f"{mode}-{i}-{temperature:g}" for i in range(n)]))


# ---------------------------------------------------------------- addresses

def routes() -> dict[str, list[Any]]:
    """``"METHODS rule"`` → endpoint name and whether the view needs the cluster."""
    app = create_app()
    return {f"{','.join(sorted((rule.methods or set()) - {'HEAD', 'OPTIONS'}))} {rule.rule}":
            [rule.endpoint, bool(getattr(app.view_functions[rule.endpoint], "_requires_fasrc", False))]
            for rule in sorted(app.url_map.iter_rules(), key=lambda rule: (rule.rule, rule.endpoint))}


# ---------------------------------------------------------------- job scripts

def _script(step_id: str, form: dict[str, str]) -> dict[str, Any]:
    step = STEPS.get(step_id)
    values = job_config.with_fasrc_params(step_id, step.fill_task_params(form))
    values["partition"] = step.partition_for(values.get("partition"))
    resources = step.fit_resources(StepResources.from_form(values, step.defaults))
    values["n_cpus"] = str(resources.n_cpus)
    built = step.build_sbatch_body(params=values, resources=resources, cfg=fasrc_config.load(),
                                   label=f"the \"{step_id}\"\njob's label")
    body = built.pop("body")
    command = body.split("python -u ", 1)[1].split("\n\n", 1)[0]
    return {**built, "sbatch": [line for line in body.splitlines() if line.startswith("#SBATCH")],
            "command": re.sub(r" \\\n\s*", " ", command), "sha256": hashlib.sha256(body.encode()).hexdigest()}


def scripts() -> dict[str, Any]:
    """The job script of every form, or the message of the error it raises."""
    out: dict[str, Any] = {}
    for step_id, forms in FORMS.items():
        for form in forms:
            key = f"{step_id} {json.dumps(form, sort_keys=True)}"
            try:
                out[key] = _script(step_id, form)
            except ValueError as error:
                out[key] = f"{type(error).__name__}: {error}"
    step = STEPS.get("euclid_verify_photometry")
    out["full text"] = step.build_sbatch_body(
        params={}, resources=step.defaults, cfg=fasrc_config.load(), label="check")["body"]
    return out


# ---------------------------------------------------------------- answers

def _event(kind: str, value: Any, ts: float) -> str:
    return json.dumps({"ts": ts, "kind": kind, "value": value}) + "\n"


def _training_events(task: int) -> str:
    """The event stream of one training task: stages, steps, resources, metrics, a warning and an error."""
    out = _event("stage", "load", 1.0) + _event("stage", "train", 2.0)
    for i in range(1, 4):
        out += _event("step", {"current": 100 * i, "total": 1000 * (task + 1), "label": "train"}, 10.0 * i ** 2)
        out += _event("resource", {"cpu": 10.0 * i, "gpu": 20.0 * i, "gpu_mem": 5.0 * i}, 10.0 * i)
    out += _event("metric", {"step": 200, "loss": 0.5, "saved": True}, 40.0)
    out += _event("metric", {"step": 300, "loss": 0.4}, 50.0)
    return out + _event("warn", "slow disk", 51.0) + _event("error", "bad crop", 52.0) + '{"kind": "st'


def _generation_events() -> str:
    """The event stream of a generation job with worker processes."""
    out = _event("stage", "train split", 1.0) + _event("parallel", {"total": 100, "workers": 2}, 2.0)
    for i in range(1, 5):
        out += _event("worker", {"worker_id": i % 2, "current": 10 * i, "total": 50, "pid": 70 + i % 2}, 20.0 * i)
    return out


SQUEUE = """\
701_0|ensemble-train-x|RUNNING|1:00:00|2-00:00:00|1|holygpu01|2026-09-21T10:00:00
701_1|ensemble-train-x|PENDING|0:00|2-00:00:00|1|(Resources)|N/A
702|synthetic-data-x|RUNNING|10:00|6:00:00|1|holy7c01|2026-09-21T13:00:00
703|star-catalog-x|PENDING|0:00|30:00|1|(Priority)|2026-09-22T00:00:00
"""
SACCT = """\
704|COMPLETED|0:0|2026-09-20T10:00:00|2026-09-20T11:00:00|3600|57600|08:00:00||32G|16|cpu=16|16|cpu=16,gres/gpu=1,mem=32G|2-00:00:00|
704.batch|COMPLETED|0:0|2026-09-20T10:00:00|2026-09-20T11:00:00|3600|57600|08:00:00|12000000K||||16||||gres/gpumem=9000M,gres/gpuutil=71
"""
JOBSTATS = """\
                       Slurm Job Statistics
         Job ID: 702
       Job Name: synthetic-data
          State: RUNNING
      CPU Cores: 16
     CPU Memory: 64GB (4GB per CPU-core)
           GPUs: 1
       Run Time: 00:10:00
     Time Limit: 06:00:00
  CPU utilization  [||||||||||     40%]
  GPU utilization  [||||||||||     60%]
  CPU utilization per node (CPU time used/run time)
      holy7c01: 01:04:00/02:40:00 (efficiency=40.0%)
  CPU memory usage per node - used/allocated
      holy7c01: 12GB/64GB (0.8GB/4GB per core of 16)
  GPU utilization per node
      holy7c01 (GPU 0): 60%
  GPU memory usage per node - maximum used/total
      holy7c01 (GPU 0): 10GB/40GB (25.0%)
                                Notes
  * This job uses little
    memory.
"""
LOGS = "\n".join(f"{NOW - 100 * i}\t{size}\t/n/repo/logs/{name}" for i, (size, name) in enumerate((
    (10, "pipeline/ensemble-train-x-701_0.out"), (3, "pipeline/ensemble-train-x-701_0.err"),
    (20, "jobs/synthetic-data-x.out"), (30, "pipeline/old-by-hand.out"), (1, "pipeline/old-by-hand.err"),
    ("bad", "pipeline/broken.out"), (5, "pipeline/notes.txt"))))
TRAINING_LOG = "step,wall_time,loss,psnr_stretched\n" + "".join(
    f"{i},{NOW - 1000 + i},{1 / (i + 1):.4f},{30 + i / 100:.2f}\n" for i in range(1300))


class FakeSSH:
    """A connected session that answers every command of the console from tables and records it."""

    def __init__(self, *, log_of: str = "training_log.csv") -> None:
        self.calls: list[str] = []
        self.log_of = log_of
        self.cfg = SimpleNamespace(target="t@host", socket="/tmp/none.sock")

    def is_connected(self) -> bool:
        return True

    def connect(self) -> None:
        self.calls.append("<connect>")

    def disconnect(self) -> None:
        self.calls.append("<disconnect>")

    def run(self, cmd: str, timeout: float = 60, binary: bool = False) -> tuple[int, str, str]:
        self.calls.append(f"[{timeout:g} s] {cmd}")
        if "printf '\\036" in cmd:
            return 0, "".join(f"\x1e{i}\x1f{self._events(path)}" for i, path in
                              re.findall(r"printf '\\036(\d+)\\037'; cat (\S+)", cmd)), ""
        if cmd.startswith("cat /"):
            return 0, self._events(cmd.split()[1]), ""
        for needle, answer in (
            ("squeue", SQUEUE), ("sacct", SACCT), ("jobstats", JOBSTATS), ("sbatch", "Submitted batch job 9001\n"),
            ("git rev-parse", "main\n2 1\n" + "a" * 40 + "\nabc123\tA subject\t2 hours ago\n M x.py\n?? y\n"),
            ("git pull", "Updating\n__CHANGED__\nenvironment.yml\nREADME.md\n"),
            ("du -shL", "1.2G\t/d/images\n3M /d/psf\n---\n/d/a.tfrecord\t12\n/d/b.tfrecord\tx\n---\n"
                        "/c/ckpt-1\t5\t2026-09-21 10:00\n"),
            ("-printf '%y", "f|10|1.5|b.fits\nd|4096|2.5|Dir\nl|3|1|link\nf|x|1|a.txt\np|0|0|pipe\nbad\n"),
            ("-printf '%T@", LOGS), ("head -n 50000", TRAINING_LOG if self.log_of in cmd else ""), ("ls -t", "/n/ens/member_07/training_log.csv\n"),
            ("grep -n", "3:an error\n17:Error: again\nnot numbered\n"), ("wc -l", "130\n"), ("sed -n", "some lines\n"),
            ("tail -n", "the end\n"), ("ln -sfn", "linked: euclid_psf -> /n/repo/data/euclid_psf\n"),
            ("ls -d", "ckpt=1\neuclid_cutouts=0\neuclid_psf=1\nsynthetic_records=0\n"),
        ):
            if needle in cmd:
                return 0, answer, ""
        return 0, "", ""

    @staticmethod
    def _events(path: str) -> str:
        if "synthetic" in path:
            return _generation_events()
        return _training_events(int(path.rsplit("_", 1)[1].split(".")[0])) if "701_" in path else ""

    def write_text(self, path: str, text: str, *, executable: bool, timeout: float) -> tuple[int, str, str]:
        digest = hashlib.sha256(text.encode()).hexdigest()
        self.calls.append(f"[{timeout:g} s] write {path} executable={executable} {digest}")
        return 0, "", ""

    def stream(self, cmd: str) -> Iterator[str]:
        self.calls.append(f"stream {cmd}")
        yield from ("resolving", "__EP_ALIVE__", "Proceed ([y]/n)? __EP_ALIVE__", "done\r", "__EP_EXIT__=141 0")

    def rsync_pull(self, remote_path: str, local: str, extra_args: Any = None, timeout: float = 0) -> tuple[int, str, str]:
        self.calls.append(f"pull {remote_path} {local} {list(extra_args or ())}")
        return 0, "sent 1 file", ""

    rsync_push = rsync_pull


def _seed_jobs() -> None:
    """Five submissions: a running array, a running and a queued job, a finished one and one lost from the queue."""
    train = {"mode": "add", "member_names": "member_01,member_02", "array_count": 2, "array_max_parallel": 2}
    jobs = (
        ("701", "ensemble_train", "ensemble-train-x-%A_%a", "RUNNING", NOW - 3600, train),
        ("702", "synthetic_generate", "synthetic-data-x", "PENDING", NOW - 600, {"_blob": "x" * 2000, "force": "1"}),
        ("703", "euclid_query", "star-catalog-x", "PENDING", NOW - 60, {"num_stars": "500"}),
        ("704", "ensemble_train", "ensemble-train-y", "RUNNING", NOW - 90_000, {"mode": "continue", "members": "member_01"}),
        ("705", "tng_grid", "tng-grid-y", "PENDING", NOW - 80_000, {}),
    )
    clock = time.time
    for jobid, step_id, name, state, submitted, params in jobs:
        paths = {kind: f"/n/repo/logs/pipeline/{name}.{kind}" for kind in ("out", "err", "events")}
        time.time = lambda submitted=submitted: submitted
        fasrc_jobs.DB.insert(jobid, label=f"job {jobid}", params=params, script_path=f"/n/repo/{name}.sh",
                             log_path=paths["out"], err_path=paths["err"], events_path=paths["events"])
        fasrc_jobs.DB.set_step_id(jobid, step_id)
        fasrc_jobs.DB.update_state(jobid, state=state, started_at=submitted + 30 if state == "RUNNING" else None)
        fasrc_jobs.JOBLOG.record_submission(JobRecord(
            jobid=jobid, step_id=step_id, label=f"job {jobid}", submitted_at=f"2026-09-{10 + int(jobid) % 10}T00:00:00Z",
            partition="shared", req_cpus=4, req_memory="8G", req_time_limit="1:00:00",
            params_json=json.dumps(params, separators=(",", ":"), sort_keys=True), events_path=paths["events"]))
    time.time = clock


RESOURCES = {"n_cpus": "2", "n_gpus": "0", "memory": "8", "time_limit": "1:00:00"}
OK = {**RESOURCES, "confirm": "yes"}
LOG = "/n/repo/logs/pipeline/ensemble-train-x-701_0.out"

#: In place of an address: one pass of the thread that sends queued jobs.
QUEUE_PASS = "<queue pass>"

#: The requests without a session, then with one. ``None`` as the form is a GET.
OFFLINE: tuple[tuple[str, dict[str, str] | None], ...] = (
    ("/api/fasrc/config", None), ("/api/fasrc/status", None), ("/api/fasrc/git-status", None),
    ("/api/fasrc/queue", None), ("/api/fasrc/queue/state", None), ("/api/fasrc/steps/status", None),
    ("/api/fasrc/history", None), ("/api/fasrc/steps/euclid_query/history?num_stars=500", None),
    ("/api/fasrc/current-submission", None), ("/api/fasrc/jobs/702/status", None), ("/api/fasrc/runs", None),
    ("/api/fasrc/mirror/status", None), ("/api/fasrc/steps/euclid_query/submit", OK),
    ("/api/fasrc/cancel", {"jobid": "702"}), ("/api/tracking/state", None), ("/api/tracking/sync", {}),
    ("/api/sky/records/sources", None), ("/api/vis/list.json", None),
)
ONLINE: tuple[tuple[str, dict[str, str] | None], ...] = (
    ("/api/fasrc/config", {"data_dir": "/n/scratch/data2"}), ("/api/fasrc/config", {"data_dir": "/n/scratch/data"}),
    ("/api/fasrc/status", None), ("/api/fasrc/git-status", None), ("/api/fasrc/git-pull", {}),
    ("/api/fasrc/data-listing", None), ("/api/fasrc/files", None), ("/api/fasrc/files?dir=/n/scratch/data/images/", None),
    ("/api/fasrc/files?dir=/etc", None), ("/api/fasrc/bootstrap-data", {}), ("/api/fasrc/steps/status", None),
    # The live pages reconcile the stored states with the queue.
    ("/api/fasrc/current-submission", None), ("/api/fasrc/jobs/701/status", None), ("/api/fasrc/jobs/702/status", None),
    ("/api/fasrc/jobs/1/status", None), ("/api/fasrc/queue", None), ("/api/fasrc/runs", None),
    ("/api/fasrc/runs?page=1&page_size=3", None), ("/api/fasrc/runs?page=x&page_size=y", None),
    ("/api/fasrc/history", None), ("/api/fasrc/history?step=ensemble_train&state=running&limit=1&offset=1", None),
    ("/api/fasrc/history?state=unresolved&q=TNG", None),
    ("/api/fasrc/steps/euclid_query/history", {"num_stars": "500", "n_cpus": "3", "confirm": "yes"}),
    ("/api/fasrc/steps/nothing/history", None),
    (f"/api/fasrc/runs/training-curve.json?started_at={NOW - 900}", None),
    (f"/api/fasrc/runs/training-curve.json?started_at={NOW - 990}&ended_at={NOW - 980}", None),
    ("/api/fasrc/runs/training-curve.json?started_at=x", None), ("/api/fasrc/runs/training-curve.json", None),
    (f"/api/fasrc/runs/log?path={LOG}", None), (f"/api/fasrc/runs/log?path={LOG}&lines=1", None),
    (f"/api/fasrc/runs/log?path={LOG}&lines=x&page=0", None), (f"/api/fasrc/runs/log?path={LOG}&page=1&page_size=60", None),
    (f"/api/fasrc/runs/log?path={LOG}&page=9&page_size=x", None), (f"/api/fasrc/runs/log?path={LOG}&grep=an%20error", None),
    (f"/api/fasrc/runs/log?path={LOG}&grep=%20", None), ("/api/fasrc/runs/log", None), ("/api/fasrc/runs/log?path=/a.txt", None),
    ("/api/fasrc/runs/log?path=/a.out", None), ("/api/fasrc/runs/log?path=/n/repo/logs/../a.out", None),
    ("/api/fasrc/cancel", {"jobid": "703"}), ("/api/fasrc/cancel", {"jobid": "701_1"}), ("/api/fasrc/cancel", {"jobid": "x"}),
    # 701 and 702 are live, but the queue knows no submission of its own: the first submission goes out.
    ("/api/fasrc/steps/euclid_query/submit", RESOURCES), ("/api/fasrc/steps/euclid_query/submit", {"confirm": "yes"}),
    ("/api/fasrc/steps/nothing/submit", OK), ("/api/fasrc/steps/euclid_query/submit", {**OK, "num_stars": "many"}),
    ("/api/fasrc/steps/archive_field_sample/submit", {**OK, "force_redownload": "1"}),
    ("/api/fasrc/steps/ensemble_train/submit", {**OK, "partition": "gpu_test", "time_limit": "13:00:00"}),
    ("/api/fasrc/steps/ensemble_train/submit", {**OK, "member_spec": "{}"}),
    ("/api/fasrc/steps/archive_field_sample/submit", {**OK, "force_redownload": "1", "confirm_force_redownload": "1",
                                                      "label": "fields again", "partition": "gpu"}),
    ("/api/fasrc/steps/synthetic_generate/submit", OK), ("/api/fasrc/queue/state", None),
    ("/api/fasrc/queue/remove", {"id": "nothing"}), ("/api/fasrc/queue/resume", {}), ("/api/fasrc/queue/clear", {}),
    ("/api/fasrc/refresh-accounting", {"scope": "some"}), ("/api/fasrc/refresh-accounting", {}),
    ("/api/fasrc/mirror/trigger", {}), ("/api/fasrc/mirror/trigger", {"confirm": "1"}), ("/api/fasrc/mirror/status", None),
    ("/api/fasrc/env-update", {}),
    # With nothing live, a submission goes out at once, the next one waits, and the queue sends it later.
    ("/api/fasrc/cancel", {"jobid": "701"}), ("/api/fasrc/cancel", {"jobid": "702"}),
    ("/api/fasrc/steps/synthetic_generate/submit", {**OK, "label": "new fields"}),
    ("/api/fasrc/steps/ensemble_train/submit", {**OK, "count": "2"}), (QUEUE_PASS, None),
    ("/api/fasrc/cancel", {"jobid": "9001"}), (QUEUE_PASS, None), ("/api/fasrc/queue/state", None),
    ("/api/fasrc/queue/resume", {}), (QUEUE_PASS, None), ("/api/fasrc/queue/state", None),
    ("/api/fasrc/history?step=ensemble_train", None), ("/api/tracking/jobs?campaign=unassigned", None),
    ("/api/tracking/jobs?campaign=unassigned&ids=1", None), ("/api/tracking/jobs?campaign=unassigned&q=TRAIN&limit=1", None),
    ("/api/fasrc/disconnect", {}), ("/api/fasrc/connect", {}),
)
TRACKING: tuple[tuple[str, dict[str, str] | None], ...] = (
    ("/api/tracking/state", None), ("/api/tracking/new", {}), ("/api/tracking/new", {"title": "First", "description": "d"}),
    ("/api/tracking/new", {"title": "Second"}), ("/api/tracking/log", {"text": " "}), ("/api/tracking/log", {"text": "a note"}),
    ("/api/tracking/log", {"text": "# New\n", "mode": "replace"}), ("/api/tracking/backup", {"kind": "cube"}),
    ("/api/tracking/backup", {"kind": "fits", "path": "/etc/hosts"}),
    ("/api/tracking/backup", {"kind": "image", "path": "{root}/vis/a.png", "comment": "c", "name": "pic"}),
    ("/api/tracking/backup", {"kind": "model", "ckpt_dir": "/etc"}),
    ("/api/tracking/backup", {"kind": "model", "comment": "c", "name": "net"}),
    ("/api/tracking/jobs", None), ("/api/tracking/jobs?q=JOB&limit=1&offset=1", None), ("/api/tracking/jobs?ids=1", None),
    ("/api/tracking/jobs?campaign=nothing", None), ("/api/tracking/state", None), ("/api/tracking/campaign/current", None),
    ("/api/tracking/campaign/nothing", None), ("/api/tracking/sync", {}),
    ("/api/tracking/timetravel/restore", {}), ("/api/tracking/timetravel/restore", {"campaign": "nothing"}),
    ("/api/tracking/timetravel/restore", {"model": "net", "remote": "1"}),
    ("/api/tracking/timetravel/restore", {"backup": "pic", "kind": "cube"}),
    ("/api/tracking/timetravel/restore", {"backup": "no", "kind": "image"}),
    ("/api/tracking/timetravel/open", {"short": "abcd123"}), ("/api/tracking/timetravel/stop", {"short": "abcd123"}),
    ("/api/tracking/timetravel/remove", {"short": "abcd123"}), ("/api/tracking/timetravel/remove", {"short": ".."}),
    ("/api/tracking/timetravel/stop", {"short": "abcdef0"}), ("/api/tracking/save", {}), ("/api/tracking/save", {}),
)
RECORDS: tuple[tuple[str, dict[str, str] | None], ...] = (
    ("/api/sky/records/sources?subset=all", None), ("/api/sky/records/sources?subset=validate", None),
    ("/api/sky/records/sources?index=x", None), ("/api/sky/records/sources?index=-1", None),
    ("/api/sky/records/source?index=0", None), ("/api/sky/records/source?index=0&row=0", None),
    ("/api/sky/sync", {"subsets": "all"}), ("/api/sky/sync", {"kinds": "x"}), ("/api/sky/sync?subsets=,", {}),
    ("/api/sky/sync", {"subsets": "test", "kinds": "dirty,sources"}), ("/api/sky/generate-sr", {}),
    ("/api/sky/at", None), ("/api/sky/at?ra=x&dec=1", None), ("/api/sky/at?ra=inf&dec=1", None),
    ("/api/sky/at?ra=400&dec=1", None), ("/api/sky/layer/nothing", None),
    ("/api/sky/jwst/footprints?ra=1&dec=1&r=9", None), ("/api/sky/jwst/footprints?ra=1", None),
    ("/api/sky/jwst/discover", {"region": "1,2"}), ("/api/sky/jwst/discover", {"region": "1,2,11"}),
    ("/api/sky/jwst/discover", {"region": "a"}), ("/api/sky/jwst/discover", {"fields": "nothing"}),
    ("/api/sky/jwst/pair", {"size_arcsec": "0"}), ("/api/sky/jwst/pair", {"filter": "F1"}),
    ("/api/sky/jwst/pair", {"obs_id": "nothing"}), ("/api/sky/jwst/pair", {"dec": "1"}),
)

CHECKOUT = str(REFERENCE.resolve().parents[2])
#: A list with more entries is stored by its length, its ends and its SHA-256.
LONG_LIST = 60
#: Names drawn anew in every run.
VOLATILE = {"job_id", "id"}
MARKS = re.compile(r"20\d\d-\d\d-\d\d[T ]\d\d:\d\d(:\d\d)?(\.\d+)?(Z|[+-]\d\d:?\d\d)?|20\d{6}[T_-]?\d{6}Z?")


def _plain(value: Any, root: str) -> Any:
    """``value`` without the marks of one run; the seeded times stay."""
    if isinstance(value, dict):
        return {key: "<volatile>" if key in VOLATILE and isinstance(entry, str) else _plain(entry, root)
                for key, entry in value.items()}
    if isinstance(value, list):
        if len(value) > LONG_LIST:
            digest = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
            return {"length": len(value), "first": value[0], "last": value[-1], "sha256": digest}
        return [_plain(entry, root) for entry in value]
    if isinstance(value, float) and value > NOW + 1e6:
        return "<now>"
    return MARKS.sub("<time>", value.replace(root, "<tmp>").replace(CHECKOUT, "<repo>")) if isinstance(value, str) else value


def _finished(job_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        job = JOBS.get(job_id)
        if job is not None and job.to_dict()["status"] != "running":
            record = job.to_dict()
            return {key: record.get(key) for key in ("label", "kind", "status", "error", "result", "log")}
        time.sleep(0.01)
    raise TimeoutError(f"job {job_id} did not finish")


def _ask(client: Any, ssh: FakeSSH | None, url: str, form: dict[str, str] | None, root: str) -> dict[str, Any]:
    """The answer to one request, the commands it sent and the job it started."""
    if ssh is not None:
        ssh.calls.clear()
    if url == QUEUE_PASS:
        client.application.extensions["euclid_polish.fasrc_queue_step"]()
        return _plain({"ssh": list(ssh.calls) if ssh is not None else []}, root)
    form = None if form is None else {key: value.replace("{root}", root) for key, value in form.items()}
    response = client.get(url) if form is None else client.post(url, data=form)
    out = {"status": response.status_code, "json": response.get_json()}
    if response.status_code == 200 and isinstance(out["json"], dict) and out["json"].get("job_id"):
        out["job"] = _finished(out["json"]["job_id"])
    if ssh is not None:
        out["ssh"] = list(ssh.calls)
    return _plain(out, root)


def _stub_timetravel(monkeypatch: pytest.MonkeyPatch, calls: list[Any]) -> None:
    """A time travel that records what it is asked instead of checking code out and starting a server."""
    def record(name: str, answer: Any) -> None:
        def stub(*args: Any, **kwargs: Any) -> Any:
            calls.append([name, *("<ssh>" if isinstance(arg, FakeSSH) else arg for arg in args), kwargs])
            return answer
        monkeypatch.setattr(timetravel, name, stub)

    record("prepare_local_sandbox", {"short": "abcd123"})
    record("write_home_fasrc_config", None)
    record("prepare_remote_sandbox", {"ok": True, "worktree": "/n/w"})
    record("set_sandbox_remote", None)
    record("spawn_server", {"ok": True, "url": "http://127.0.0.1:1"})
    record("stop_server", {"ok": True, "stopped": True})
    record("remove_sandbox", {"ok": True, "removed": True})
    monkeypatch.setattr(timetravel, "list_sandboxes", lambda: [{"short": "abcd123"}])


def _connected(monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> FakeSSH:
    ssh = FakeSSH(**kwargs)
    monkeypatch.setattr(remote.STATE, "ssh", ssh)
    return ssh


def answers(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Every request of the tables above, in order, each with its answer."""
    here = str(root)
    monkeypatch.setattr(git_ops, "head", lambda: "b" * 40)
    monkeypatch.setattr(git_ops, "relation", lambda local, remote_head: f"{local[:2]}:{remote_head[:2]}")
    monkeypatch.setattr(store, "git_commit_info", lambda _root: {
        "hash": "c" * 40, "short": "c" * 8, "branch": "main", "dirty": True, "subject": "s"})
    monkeypatch.setattr(remote.STATE, "connected_at", NOW - 10)
    monkeypatch.setattr(remote.STATE, "last_error", "not yet")
    monkeypatch.setattr(fasrc_mirror.MIRROR, "status", fasrc_mirror.MirrorStatus())
    monkeypatch.setattr(fasrc_fetcher, "fetch_one_file", lambda path, **_options: SimpleNamespace(
        ok=path.endswith(".csv"), size_bytes=10, error="not there", local_path=None))
    for module in ("record_jobs", "routes.views"):
        monkeypatch.setattr(f"euclid_polish.web.{module}._sky_records_local_dir", lambda: str(root / "records"))
    monkeypatch.setattr(Config, "VIS_DIR", str(root / "vis"))
    for name in ("vis", "ckpt/wdsr"):
        (root / name).mkdir(parents=True, exist_ok=True)
    (root / "vis" / "a.png").write_bytes(b"png")
    (root / "ckpt" / "wdsr" / "checkpoint").write_text("ckpt-1")
    _seed_jobs()
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    monkeypatch.setattr(remote.STATE, "ssh", None)
    out: dict[str, Any] = {"offline": [_ask(client, None, url, form, here) for url, form in OFFLINE]}
    ssh = _connected(monkeypatch)
    monkeypatch.setattr(remote, "SSHSession", lambda _cfg: ssh)
    out["online"] = [_ask(client, ssh, url, form, here) for url, form in ONLINE]
    ssh = _connected(monkeypatch, log_of="member_07/")
    out["curve of a member"] = _ask(client, ssh, f"/api/fasrc/runs/training-curve.json?started_at={NOW - 10}", None, here)
    ssh = _connected(monkeypatch)
    calls: list[Any] = []
    _stub_timetravel(monkeypatch, calls)
    out["tracking"] = [_ask(client, ssh, url, form, here) for url, form in TRACKING]
    out["timetravel"] = _plain(json.loads(json.dumps(calls, default=str)), here)
    ssh = _connected(monkeypatch)
    out["records"] = [_ask(client, ssh, url, form, here) for url, form in RECORDS]
    return {part: {f"{i} {'GET' if table[i][1] is None else 'POST'} {table[i][0]} {json.dumps(table[i][1])}": entry
                   for i, entry in enumerate(out[part])}
            for part, table in (("offline", OFFLINE), ("online", ONLINE), ("tracking", TRACKING), ("records", RECORDS))
            } | {"curve of a member": out["curve of a member"], "timetravel": out["timetravel"]}


def describe(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Everything the reference holds, computed by the code of this checkout."""
    isolate(root, monkeypatch)
    seen = {"routes": routes(), "scripts": scripts(), "answers": answers(root, monkeypatch)}
    return json.loads(json.dumps(seen))


def main() -> None:
    """Write the reference file."""
    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as monkeypatch:
        seen = describe(Path(folder).resolve(), monkeypatch)
    REFERENCE.write_text(json.dumps(seen, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
