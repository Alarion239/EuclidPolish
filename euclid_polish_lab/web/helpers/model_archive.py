"""Archiving trained models into the tracking store, and bringing them back."""

from __future__ import annotations

import contextlib
import os
import re
import shlex
import shutil
import zipfile

from euclid_polish.config import Config
from euclid_polish.provenance.gitinfo import capture_git
from euclid_polish.training.origin import checkpoint_exists
from euclid_polish_lab import ensemble_registry
from euclid_polish_lab.eval.stored_models import locations
from euclid_polish_lab.tracking import TrackingError
from euclid_polish_lab.tracking import default_store as tracking_default_store
from euclid_polish_lab.web import fasrc_config
from euclid_polish_lab.web.fasrc_mirror import remote_ensemble_dir
from euclid_polish_lab.web.helpers.purge_requests import request_stale_purge
from euclid_polish_lab.web.remote import STATE


def _delete_remote_member(name: str) -> str:
    """Best-effort ``rm -rf`` of the member's dir on FASRC; returns a status
    line for the job output + campaign log. Never raises — the local archive
    already succeeded, so a remote hiccup only downgrades to a reminder."""
    remote = f"{remote_ensemble_dir(fasrc_config.load()).rstrip('/')}/{name}"
    if STATE.ssh is None or not STATE.ssh.is_connected():
        return (f"NOT deleted on FASRC (not connected) — remove {remote} "
                "there manually.")
    # rm -rf guard: absolute, reasonably deep, and unmistakably a member dir.
    if not (remote.startswith("/") and remote.count("/") >= 4
            and "/ensemble/member_" in remote):
        return f"NOT deleted on FASRC (refused unsafe path {remote!r})."
    try:
        rc, _out, err = STATE.ssh.run(f"rm -rf {shlex.quote(remote)}",
                                      timeout=120)
        if rc == 0:
            return f"deleted on FASRC ({remote})."
        return (f"FASRC delete failed (rc={rc}: {err.strip()[:200]}) — "
                f"remove {remote} manually.")
    except Exception as e:  # noqa: BLE001 — remote cleanup is best-effort
        return (f"FASRC delete failed ({type(e).__name__}: {e}) — "
                f"remove {remote} manually.")


def job_archive_member(cap, *, name: str) -> dict:
    """Retire one model: zip → tracking, tombstone, delete.

    The zip lands in the active tracking campaign's ``models/``; the registry
    gets a permanent tombstone (so a FASRC mirror pulling the folder back never
    re-activates it); the local folder is deleted; the FASRC-side copy is
    deleted too (best-effort, needs the SSH session). The tombstone keeps the
    class of the model: a registered universal model goes into
    ``universal-member-NNN.zip`` and a restore brings it back as one. The
    cached outputs of the model are purged once the console is idle
    (:mod:`euclid_polish_lab.web.helpers.stale_purge`).
    """
    if not re.fullmatch(r"member_\d{2,}", name or ""):
        raise RuntimeError(f"invalid member name {name!r}")
    base = locations.ensemble_dir()
    reg = ensemble_registry.load_registry(base)
    universal = name in reg["universal"]
    if name not in reg["active"] and not universal:
        raise RuntimeError(f"{name} is not an active member or a universal model")
    if (reg.get(ensemble_registry.PRODUCTION_KEY) or {}).get("name") == name:
        raise RuntimeError(f"{name} is the production model — make another model production "
                           "first (Models › Universal)")
    src = os.path.join(base, name)
    store = tracking_default_store()
    if not store.has_current():
        raise RuntimeError(
            "no active tracking campaign — start one in Notebook › Log (New campaign…) "
            "so the archived member has somewhere to go.")
    what = "universal model" if universal else "ensemble member"
    cap.tick(0, 3, f"zipping {name}")
    try:
        meta = store.archive_model_zip(
            src, f"{'universal' if universal else 'ensemble'}-{name}",
            comment=(f"archived universal model ({base})" if universal
                     else f"archived from ensemble ({base})"))
    except TrackingError as e:
        raise RuntimeError(f"archive failed: {e}") from e
    commit = (capture_git() or {}).get("short")
    cap.tick(1, 3, "updating registry")
    ensemble_registry.archive_member_entry(
        base, name, zip_path=os.path.join("models", meta["name"]),
        commit=commit)
    shutil.rmtree(src, ignore_errors=True)
    cap.tick(2, 3, "deleting FASRC copy")
    remote_status = _delete_remote_member(name)
    store.append_log(
        f"Archived {what} `{name}` → `models/{meta['name']}` "
        f"({meta['size_bytes'] / 1e6:.1f} MB). Local member dir deleted. "
        f"FASRC copy: {remote_status}")
    cap.tick(3, 3, "done")
    print(f"  ✓ {name} → tracking {meta['name']}; FASRC copy: {remote_status}")
    request_stale_purge(f"archived {name}")
    return {"zip": meta["name"], "member": name, "class": "universal" if universal else "member",
            "remote": remote_status}


def _safe_extract(zf: zipfile.ZipFile, dest: str) -> None:
    root = os.path.realpath(dest)
    for info in zf.infolist():
        target = os.path.realpath(os.path.join(dest, info.filename))
        if target != root and not target.startswith(root + os.sep):
            raise RuntimeError(f"refusing unsafe zip entry {info.filename!r}")
    zf.extractall(dest)


def job_restore_member(cap, *, name: str) -> dict:
    """Bring an archived model back: unzip its tracking archive into the
    folder of the models and move its tombstone back to active, or to
    universal for an archived universal model (the tombstone's class)."""
    name = ensemble_registry.member_name(name)
    base = locations.ensemble_dir()
    tomb = next((t for t in ensemble_registry.archived_members(base, Config.TRACKING_DIR)
                 if t.get("name") == name), None)
    if tomb is None:
        raise RuntimeError(f"{name} is not archived")
    if not tomb.get("zip_found"):
        raise RuntimeError(f"the archive zip of {name} ({tomb.get('zip')}) is not in any "
                           "tracking campaign — it cannot be restored")
    dest = os.path.join(base, name)
    if os.path.exists(dest):
        raise RuntimeError(f"{dest} already exists — move it away before restoring")
    tmp = os.path.join(base, f".restore-{name}")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    cap.tick(0, 3, f"unzipping {os.path.basename(tomb['zip_path'])}")
    try:
        with zipfile.ZipFile(tomb["zip_path"]) as zf:
            _safe_extract(zf, tmp)
        if not checkpoint_exists(tmp):
            raise RuntimeError(f"the archive of {name} holds no checkpoint")
        cap.tick(1, 3, "installing the member directory")
        os.rename(tmp, dest)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    cap.tick(2, 3, "updating the registry")
    ensemble_registry.restore_member_entry(base, name)
    regime = "starless" if ensemble_registry.member_is_starless(dest) else "starfull"
    universal = ensemble_registry.tombstone_class(tomb) == ensemble_registry.UNIVERSAL_CLASS
    with contextlib.suppress(Exception):
        tracking_default_store().append_log(
            f"Restored universal model `{name}` from `{tomb.get('zip')}` "
            f"({tomb.get('campaign')})." if universal else
            f"Restored ensemble member `{name}` from `{tomb.get('zip')}` "
            f"({tomb.get('campaign')}).")
    cap.tick(3, 3, "done")
    print(f"  ✓ {name} restored from {tomb['zip_path']} ({regime})")
    return {"member": name, "zip": tomb["zip_path"], "regime": regime}
