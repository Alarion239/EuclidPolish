"""Copying the models from the cluster to this computer, when asked.

Nothing starts it by itself: ``rsync --delete-after`` removes local files the cluster does not have.

The registry of the models lives outside the copied directory, so the copy cannot remove it. A model that
was trained on the cluster but is not registered here is left out, or it would be registered as a side
effect; Models > Universal pulls it. A registered one is refreshed in place.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

from euclid_polish_lab.ensemble_registry import default_ensemble_dir
from euclid_polish_lab.web import fasrc_config
from euclid_polish_lab.web.helpers.purge_requests import request_stale_purge
from euclid_polish_lab.web.helpers.training_jobs import unregistered_universal_names
from euclid_polish_lab.web.jobs import REGISTRY as JOB_REGISTRY
from euclid_polish_lab.web.jobs import Job
from euclid_polish_lab.web.remote import STATE

_JOB_KIND = "fasrc-mirror"


def remote_ensemble_dir(cfg) -> str:
    """The ensemble dir on FASRC: sibling of the remote checkpoint dir
    (members in ``member_NN/``, as :func:`default_ensemble_dir` locally)."""
    parent = os.path.dirname(cfg.ckpt_dir.rstrip("/")) or "."
    return os.path.join(parent, "ensemble")


@dataclass
class MirrorStatus:
    last_run_at: float | None = None
    last_rc:     int | None = None
    last_error:  str = ""
    last_stdout: str = ""
    remote_dir:  str = ""
    local_dir:   str = ""


class Mirror:
    """rsync ``<remote ensemble>/`` → the local ensemble dir, on request."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status = MirrorStatus()

    def trigger(self) -> MirrorStatus:
        """One synchronous sync (serialized: a second caller waits)."""
        with self._lock:
            self._sync_once()
        return self.status

    def _sync_once(self) -> None:
        if STATE.ssh is None or not STATE.ssh.is_connected():
            self.status.last_error = "ssh not connected"
            self.status.last_run_at = time.time()
            return
        cfg = fasrc_config.load()
        remote = remote_ensemble_dir(cfg).rstrip("/") + "/"
        local  = (cfg.local_ckpt_mirror or default_ensemble_dir()).rstrip("/")
        os.makedirs(local, exist_ok=True)
        # FASRC-only universal models stay out (an excluded dir is neither
        # copied nor deleted by --delete-after).
        excludes = [f"--exclude=/{name}/" for name in unregistered_universal_names(local)]
        try:
            rc, out, err = STATE.ssh.rsync_pull(
                remote, local,
                extra_args=["--delete-after", *excludes],
                timeout=600,
            )
        except Exception as e:
            self.status.last_run_at = time.time()
            self.status.last_rc = -1
            self.status.last_error = f"{type(e).__name__}: {e}"
            return
        self.status.last_run_at = time.time()
        self.status.last_rc = rc
        self.status.last_error  = err.strip() if rc != 0 else ""
        self.status.last_stdout = out.strip()[-2000:]
        self.status.remote_dir  = remote
        self.status.local_dir   = local


MIRROR = Mirror()


def status() -> dict[str, Any]:
    """The last copy, and the id of the job of one that runs now."""
    running = JOB_REGISTRY.running(_JOB_KIND)
    return {**asdict(MIRROR.status), "job_id": running.job_id if running else None}


def start_pull() -> tuple[Job, bool]:
    """Copy in a local job: ``(job, whether it is new)``. A copy that already runs is returned instead."""
    def run(cap: Any) -> dict[str, Any]:
        cap.write("$ rsync --delete-after <FASRC ensemble>/ <local mirror>\n")
        last = MIRROR.trigger()
        cap.write((last.last_stdout or "") + "\n")
        if last.last_rc != 0:
            raise RuntimeError(last.last_error or f"rsync exit {last.last_rc}")
        request_stale_purge("mirrored the FASRC ensemble")
        return {"last_rc": last.last_rc, "remote_dir": last.remote_dir,
                "local_dir": last.local_dir, "last_run_at": last.last_run_at}

    return JOB_REGISTRY.spawn_exclusive("FASRC: pull network checkpoints", run, kind=_JOB_KIND)
