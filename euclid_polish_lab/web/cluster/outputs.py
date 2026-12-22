"""The steps a page offers, with their last settings and whether their results exist on the cluster."""

from __future__ import annotations

import shlex
import subprocess
from collections.abc import Callable
from typing import Any

from euclid_polish_lab.web import fasrc_config, fasrc_jobs
from euclid_polish_lab.web.fasrc_config import FasrcConfig
from euclid_polish_lab.web.fasrc_mirror import remote_ensemble_dir
from euclid_polish_lab.web.remote import STATE, SSHError, SSHRunner
from euclid_polish_lab.web.steps.registry import REGISTRY as STEPS
from euclid_polish_lab.web.steps.resources import GPU_TEST_MAX_CPUS_PER_GPU, GPU_TEST_PARTITION

#: Results of the steps on the cluster. ``ckpt`` is the directory whose ``member_NN/`` hold the models.
_ARTIFACT_PATHS: dict[str, Callable[[FasrcConfig], str]] = {
    "ckpt":              remote_ensemble_dir,
    "euclid_cutouts":    lambda cfg: f"{cfg.data_dir}/euclid_stars/cutouts/VIS",
    "euclid_psf":        lambda cfg: f"{cfg.data_dir}/euclid_psf/euclid_psf_VIS.fits",
    "synthetic_records": lambda cfg: f"{cfg.data_dir}/images/records_v2/clean_train.tfrecord",
}
_STEP_OUTPUTS: dict[str, tuple[str, ...]] = {
    "download_euclid_cutouts": ("euclid_cutouts",),
    "extract_euclid_psf":      ("euclid_psf",),
    "synthetic_generate":      ("synthetic_records",),
    "ensemble_train":          ("ckpt",),
}


def steps_status() -> dict[str, Any]:
    """Every step with its form, the settings of its last good run and its results.

    ``exists`` is ``None`` for a result that could not be looked up, so the forms also work offline.
    """
    cfg = fasrc_config.load()
    ssh = STATE.ssh
    connected = ssh is not None and ssh.is_connected()
    paths = {key: path_of(cfg) for key, path_of in _ARTIFACT_PATHS.items()}
    exists = dict.fromkeys(paths) | (_look_up(ssh, paths) if ssh is not None and connected else {})
    history = fasrc_jobs.JOBLOG.history_by_step()
    return {
        "ssh_connected": connected,
        "steps": [{
            "step_id":        step.step_id,
            "label":          step.label,
            "needs_gpu":      step.needs_gpu,
            "fixed_cpus":     step.fixed_cpus,
            "fixed_gpus":     step.fixed_gpus,
            "test_partition": step.test_partition,
            "test_cpus_per_gpu": (GPU_TEST_MAX_CPUS_PER_GPU
                                  if step.test_partition == GPU_TEST_PARTITION else None),
            "defaults":       step.defaults.to_dict(),
            "task_params":    step.task_param_schema(),
            "last_params":    step.last_task_params(history.get(step.step_id, [])),
            "outputs":        [{"key": key, "path": paths[key], "exists": exists[key]}
                               for key in _STEP_OUTPUTS.get(step.step_id, ())],
        } for step in STEPS.all()],
        "artifacts": exists,
        "remote_paths": {"data_dir": cfg.data_dir, "ckpt_dir": cfg.ckpt_dir, "logs_dir": "logs/pipeline"},
    }


def _look_up(ssh: SSHRunner, paths: dict[str, str]) -> dict[str, bool]:
    """Which of the paths exist, asked in one command. Models exist once one member has a checkpoint."""
    def test(key: str, path: str) -> str:
        if key == "ckpt":
            return f"ls -d {shlex.quote(path)}/member_*/checkpoint >/dev/null 2>&1"
        return f"test -e {shlex.quote(path)}"

    command = " && ".join(
        f"({test(key, path)} && echo {key}=1 || echo {key}=0)" for key, path in paths.items())
    try:
        rc, out, _err = ssh.run(command, timeout=10)
    except (subprocess.TimeoutExpired, SSHError):
        return {}
    answers = dict(line.strip().split("=", 1) for line in out.splitlines() if "=" in line) if rc == 0 else {}
    return {key: answers[key] == "1" for key in paths if key in answers}
