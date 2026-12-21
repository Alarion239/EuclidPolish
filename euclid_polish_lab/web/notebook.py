"""The notebook of experiments (the Notebook workspace).

A campaign collects backups of models, FITS files and images with the commit they were made at, a log, and
the settings of every cluster job. The store is on this computer, outside git, and is copied to the lab's
permanent storage on the cluster after every change worth keeping. See :mod:`euclid_polish_lab.tracking`.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

from euclid_polish.config import Config
from euclid_polish.observability.training_log import TrainingLog
from euclid_polish_lab.tracking import TrackingStore, default_store, sync, timetravel
from euclid_polish_lab.training.log_plot import plot_training_log
from euclid_polish_lab.web import fasrc_config, fasrc_jobs
from euclid_polish_lab.web.errors import Refused
from euclid_polish_lab.web.fasrc_gate import fasrc_connected
from euclid_polish_lab.web.helpers.paths import resolve_trackable_ckpt, resolve_trackable_file
from euclid_polish_lab.web.remote import STATE

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: The kinds of file backups and their lists in ``TrackingStore.backups_in``.
_FILE_BACKUP_LISTS = {"fits": "fits", "image": "images"}

#: A sandbox is named by the short hash of its commit. Nothing else may reach the code that builds its
#: path and removes it.
_SANDBOX_ID = re.compile(r"[0-9a-f]{4,40}")


def state() -> dict[str, Any]:
    """What the workspace shows: the campaigns, the backups of the active one, its log and the sandboxes.

    It has only the number of jobs; their records are large and come in pages (:func:`jobs_page`).
    """
    store = default_store()
    listing = store.list_campaigns()
    for campaign in listing["archived"]:
        campaign["models"] = store.backups_in(campaign["_dir"])["models"]
    return {
        "active":        listing["active"],
        "archived":      listing["archived"],
        "backups":       store.list_backups(),
        "jobs_count":    store.count_fasrc_jobs(),
        "unassigned_count": store.count_fasrc_jobs("unassigned"),
        "log_md":        store.read_log() if listing["active"] else "",
        "remote_dir":    _remote_dir(),
        "tracking_dir":  store.root,
        "ssh_connected": fasrc_connected(),
        "sandboxes":     timetravel.list_sandboxes(),
    }


def campaign(name: str) -> dict[str, Any]:
    """Everything of one campaign but its job records; ``current`` is the active one."""
    store = default_store()
    return {
        "dir": os.path.basename(store.campaign_dir(name)),
        "active": name == "current",
        "metadata": store.campaign_meta(name) or {},
        "backups": store.backups_in(name),
        "log_md": store.read_log(name),
        "jobs_count": store.count_fasrc_jobs(name),
    }


def job_ids(name: str) -> list[str]:
    """The ids of all jobs of a campaign, newest first, each once."""
    return list(dict.fromkeys(str(record["jobid"]) for record in default_store().read_fasrc_jobs(name)
                              if record.get("jobid") not in (None, "")))


def jobs_page(name: str, text: str, offset: int, limit: int) -> tuple[int, list[dict[str, Any]]]:
    """How many jobs of a campaign have ``text`` in their id, label, step or time, and one page of them.

    The large fields of their settings are left out; ``params_omitted`` has the size of each.
    """
    wanted = text.strip().lower()
    records = [record for record in default_store().read_fasrc_jobs(name)
               if wanted in " ".join(str(record.get(key) or "")
                                     for key in ("jobid", "label", "step_id", "logged_at")).lower()]
    return len(records), [_compact(record) for record in records[offset:offset + limit]]


def _compact(record: dict[str, Any]) -> dict[str, Any]:
    params = record.get("params")
    kept, omitted = fasrc_jobs.compact_params(params if isinstance(params, dict) else {})
    return {**record, "params": kept, "params_omitted": omitted}


def write_log(text: str, *, replace: bool) -> str:
    """Add a note to the log of the active campaign, or write the log anew; returns the log."""
    store = default_store()
    if replace:
        store.write_log(text)
    elif text.strip():
        store.append_log(text)
    else:
        raise Refused("empty note")
    return store.read_log()


def back_up_model(checkpoint_dir: str, comment: str, name: str | None) -> dict[str, Any]:
    """Copy a checkpoint into the active campaign, with a plot of its training log."""
    store = default_store()
    record = store.backup_model(resolve_trackable_ckpt(checkpoint_dir or Config.DEFAULT_CHECKPOINT_DIR),
                                comment, name)
    folder = store.model_backup_dir("current", record["name"])
    log = os.path.join(folder, TrainingLog.FILENAME)
    if os.path.isfile(log):
        try:
            plot_training_log(log, os.path.join(folder, "training_log.png"))
        except Exception as error:  # the copy of the checkpoint is what counts
            print(f"no plot of the training log of {record['name']}: {type(error).__name__}: {error}")
    return record


def back_up_file(kind: str, path: str, comment: str, name: str | None) -> dict[str, Any]:
    """Copy a FITS file (``fits``) or an image (``image``) into the active campaign."""
    if kind not in _FILE_BACKUP_LISTS:
        raise Refused(f"unknown kind {kind!r}")
    store = default_store()
    back_up = store.backup_fits if kind == "fits" else store.backup_image
    return back_up(resolve_trackable_file(path), comment, name)


def push() -> dict[str, Any]:
    """Copy the notebook to the cluster. ``ok`` is false without a connection; nothing here is lost then."""
    return sync.push(STATE.ssh, _remote_dir(), local_root=default_store().root)


def _remote_dir() -> str:
    cfg = fasrc_config.load()
    return sync.remote_tracking_dir(cfg.repo_path, cfg.tracking_remote_dir)


# ---------------------------------------------------------------------------
# Time travel: the exact code of a backup, running beside the console
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Origin:
    """What a sandbox is made from: a backup of a model or of a file, or the campaign itself."""

    campaign: str
    model: str = ""
    backup: str = ""
    kind: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"campaign": self.campaign, "model": self.model or None}
        return {**out, "backup": self.backup, "kind": self.kind} if self.backup else out


def known_sandbox(short: str) -> str:
    """``short`` if it names a sandbox that exists."""
    if not _SANDBOX_ID.fullmatch(short):
        raise Refused(f"invalid time-travel sandbox id {short!r}")
    if short not in {str(sandbox.get("short") or "") for sandbox in timetravel.list_sandboxes()}:
        raise Refused(f"no time-travel sandbox {short!r}")
    return short


def restore(origin: Origin, *, on_cluster: bool) -> dict[str, Any]:
    """Make a sandbox with the code of ``origin`` and start a console in it; with ``on_cluster``, also one
    on the cluster for its jobs."""
    store = default_store()
    commit_info = _commit_of(store, origin)
    if not commit_info or not commit_info.get("hash"):
        raise Refused("no git commit recorded for this backup — it was made outside a git repo, so the "
                      "exact code can't be restored.")
    commit = commit_info["hash"]
    # A model that was zipped when it was retired has the code of its commit but no checkpoint to start from.
    has_checkpoint = origin.model and not origin.backup and not origin.model.endswith(".zip")
    short = timetravel.prepare_local_sandbox(
        commit, live_data_dir=Config.DATA_DIR,
        seed_ckpt_dir=store.model_backup_dir(origin.campaign, origin.model) if has_checkpoint else None,
        source=origin.to_dict())["short"]
    # Before the console starts, so that a job submitted from it cannot touch the real folders.
    timetravel.write_home_fasrc_config(short, _sandbox_config(short))
    remote = _prepare_on_cluster(commit, short) if on_cluster else None
    server = timetravel.spawn_server(short)
    return {"ok": bool(server.get("ok")), "short": short, "url": server.get("url"), "spawn": server,
            "remote": remote, "commit": commit_info}


def _commit_of(store: TrackingStore, origin: Origin) -> dict[str, Any] | None:
    if origin.backup:
        if origin.kind not in _FILE_BACKUP_LISTS:
            raise Refused(f"kind must be one of {sorted(_FILE_BACKUP_LISTS)}")
        for record in store.backups_in(origin.campaign)[_FILE_BACKUP_LISTS[origin.kind]]:
            if record.get("name") == origin.backup:
                return record.get("commit")
        raise Refused(f"no {origin.kind} backup {origin.backup!r} in {origin.campaign!r}")
    if origin.model:
        return (store.model_backup_meta(origin.campaign, origin.model) or {}).get("commit")
    meta = store.campaign_meta(origin.campaign) or {}
    return meta.get("saved_commit") or meta.get("created_commit")


def _sandbox_config(short: str) -> dict[str, Any]:
    """The settings of the cluster with every folder inside the sandbox."""
    cfg = fasrc_config.load()
    base = timetravel.remote_sandbox_base(cfg.data_dir, short)
    return {**cfg.to_dict(),
            "repo_path":           timetravel.remote_worktree_path(cfg.repo_path, short),
            "data_dir":            f"{base}/data",
            "ckpt_dir":            f"{base}/ckpt/wdsr",
            "tracking_remote_dir": f"{base}/tracking",
            "control_socket":      f"/tmp/euclid-polish-tt-{short}.sock"}


def _prepare_on_cluster(commit: str, short: str) -> dict[str, Any]:
    cfg = fasrc_config.load()
    push_commit = ["git", "-C", _PROJECT_ROOT, "push", "origin", f"{commit}:refs/heads/timetravel/{short}"]
    result = timetravel.prepare_remote_sandbox(
        STATE.ssh, repo_path=cfg.repo_path, data_dir=cfg.data_dir, commit=commit, short=short,
        push_origin_cmd=push_commit)
    timetravel.set_sandbox_remote(short, result)
    return result
