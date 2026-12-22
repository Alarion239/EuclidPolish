"""Pulling universal models from FASRC."""

from __future__ import annotations

import json
import os
import shlex
import shutil

from euclid_polish.training.checkpoints import LAST_TRACK, prune_orphaned_checkpoints
from euclid_polish.training.origin import checkpoint_exists
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.ensemble_registry import member_fingerprint
from euclid_polish_lab.eval.stored_models import locations
from euclid_polish_lab.web import fasrc_config
from euclid_polish_lab.web.fasrc_mirror import remote_ensemble_dir
from euclid_polish_lab.web.helpers.purge_requests import request_stale_purge
from euclid_polish_lab.web.remote import STATE

#: First output line of :func:`_remote_probe`'s command: whether the remote
#: member dir holds a checkpoint.
_CKPT_YES, _CKPT_NO = "checkpoint=1", "checkpoint=0"


def _remote_probe_command(member_dir: str) -> str:
    """One shell line: ``checkpoint=1|0`` (a ``checkpoint`` manifest or an
    ``*.index`` file in the dir), then the dir's ``origin.json``."""
    q = shlex.quote(member_dir)
    return (f"if [ -f {q}/checkpoint ] || ls {q}/*.index >/dev/null 2>&1; "
            f"then echo {_CKPT_YES}; else echo {_CKPT_NO}; fi; cat {q}/origin.json")


def _remote_probe(ssh, remote_dir: str, name: str) -> tuple[dict | None, str]:
    """A FASRC member's ``origin.json`` when its dir also holds a checkpoint
    (one ssh call), else ``(None, reason)``."""
    member_dir = f"{remote_dir}/{name}"
    rc, out, err = ssh.run(_remote_probe_command(member_dir), timeout=60)
    head, _sep, body = str(out or "").partition("\n")
    if head.strip() == _CKPT_NO:
        return None, ("no checkpoint on FASRC (the job ended before its first save, or "
                      "the dir is gone)")
    if rc != 0 or head.strip() != _CKPT_YES:
        return None, f"no origin.json on FASRC ({(err or '').strip()[:160] or member_dir})"
    try:
        origin = json.loads(body)
    except (TypeError, ValueError):
        return None, "its origin.json on FASRC is unreadable"
    if not isinstance(origin, dict):
        return None, "its origin.json on FASRC is unreadable"
    return origin, ""


def _pulled_checkpoint(local: str) -> bool:
    """The rsync delivered a loadable checkpoint: its manifest AND the index
    it names (rsync copies ``checkpoint`` before the ``ckpt-*`` files)."""
    return checkpoint_exists(local) and member_fingerprint(local) is not None


def _undo_failed_pull(base: str, name: str, local: str, *, created_dir: bool,
                      was_registered: bool) -> str:
    """Clean up after a failed rsync; returns what became of the name. The
    partial dir this pull created is removed FIRST (a ``checkpoint``
    manifest without its weights would read as a pulled model, and — once
    unregistered — the bootstrap would activate it); then the registration
    this pull added is removed. A registration that predates the pull, or a
    dir that was already there with a checkpoint, stays."""
    if created_dir:
        shutil.rmtree(local, ignore_errors=True)
    if was_registered:
        return "it stays registered; pull again"
    if checkpoint_exists(local):
        return "it stays registered (a checkpoint is on disk); pull again"
    try:
        ensemble_registry.remove_universal_entry(base, name)
    except ValueError:
        return "pull again"
    return "not registered; pull again"


def _pull_one(ssh, base: str, remote: str, name: str) -> str | None:
    """Pull one universal model; ``None`` on success, else why it was not."""
    reg = ensemble_registry.load_registry(base)
    if name in reg["active"]:
        return "already a registered POLISH network"
    if name in {str(t.get("name")) for t in reg["archived"]}:
        return "archived (tombstoned) — restore it from its zip instead"
    origin, why = _remote_probe(ssh, remote, name)
    if origin is None:
        return why
    if not ensemble_registry.is_universal_origin(origin):
        return ("not a EuclidPOLISH network: its origin.json names no several input knees (asinh_knees) "
                "with an output knee")
    was_registered = name in reg["universal"]
    local = os.path.join(base, name)
    created_dir = not os.path.exists(local)
    try:
        ensemble_registry.add_universal_entry(base, name)          # before the rsync
    except ValueError as exc:
        return str(exc)
    try:
        rc, _out, err = ssh.rsync_pull(f"{remote}/{name}/", local, timeout=3600)
        failure = (None if _pulled_checkpoint(local) else
                   f"the rsync left no loadable checkpoint (rc={rc}: {(err or '').strip()[:200]})")
    except Exception as exc:  # noqa: BLE001 — a dead link fails this name only
        failure = f"the rsync failed ({type(exc).__name__}: {exc})"
    if failure is None:
        return None
    outcome = _undo_failed_pull(base, name, local, created_dir=created_dir,
                                was_registered=was_registered)
    return f"{failure} — {outcome}"


def job_universal_pull(cap, *, members: list[str]) -> dict:
    """Pull universal models from FASRC. Per name: refuse a malformed, active
    or tombstoned name; in ONE ssh call check that the remote dir holds a checkpoint
    and read its ``origin.json``, refusing a dir without a checkpoint ("no
    checkpoint on FASRC") or a model that is not universal — nothing is
    registered then; register it
    (:func:`~euclid_polish_lab.ensemble_registry.add_universal_entry`) BEFORE the
    rsync, so the registry bootstrap never activates the arriving dir; rsync
    ``<remote ensemble>/<name>/`` → ``<ensemble>/<name>/`` and prune orphaned
    checkpoint files. A failed rsync (an exception, or no loadable checkpoint
    after it) removes the registration
    this call added (and the partial dir it created); a name's failure never
    stops the others. Local job (``kind="universal-pull"``) that needs FASRC.

    Result ``{pulled: [names], refused: {name: reason}}``."""
    if not members:
        raise RuntimeError("name the universal models to pull")
    ssh = STATE.ssh
    if ssh is None or not ssh.is_connected():
        raise RuntimeError("not connected to FASRC — connect on the FASRC tab first.")
    base = locations.ensemble_dir()
    os.makedirs(base, exist_ok=True)
    remote = remote_ensemble_dir(fasrc_config.load()).rstrip("/")
    refused: dict[str, str] = {}
    names: list[str] = []
    for raw in members:
        try:
            names.append(ensemble_registry.member_name(raw))
        except ValueError:
            refused[str(raw)] = "not a member name"
    names = list(dict.fromkeys(names))
    pulled: list[str] = []
    for i, name in enumerate(names):
        cap.tick(i, len(names), f"pull {name}")
        local = os.path.join(base, name)
        pruned = 0
        try:
            why = _pull_one(ssh, base, remote, name)
            pruned = 0 if why is not None else sum(
                prune_orphaned_checkpoints(track)
                for track in (local, os.path.join(local, "loss_best"), os.path.join(local, LAST_TRACK))
                if os.path.isdir(track))
        except Exception as exc:  # noqa: BLE001 — one name never stops the others
            why = f"{type(exc).__name__}: {exc}"
        if why is not None:
            refused[name] = why
            continue
        print(f"  ✓ {name} pulled as a universal model"
              + (f" ({pruned} stale checkpoint file(s) pruned)" if pruned else ""))
        pulled.append(name)
    cap.tick(len(names), len(names), "done")
    for name, reason in refused.items():
        print(f"  ! {name} refused: {reason}")
    if pulled:
        # Real-tile member-SR cache entries of an older checkpoint go stale.
        request_stale_purge(f"pulled universal {', '.join(pulled)}")
    return {"pulled": pulled, "refused": refused}
