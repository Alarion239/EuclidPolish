"""Which trained networks are registered, and which one is production.

The registry file is ``<parent of the ensemble folder>/ensemble_registry.json``. It is not inside the ensemble
folder, because the mirror of the checkpoints (:mod:`euclid_polish_lab.web.fasrc_mirror`) runs rsync with
``--delete-after`` there, which would delete it. It holds three lists and a pointer::

    {"active": [...], "archived": [tombstone, ...], "universal": [...],
     "production": {"name": "member_238", "set_at": "..."}}

``active``
    Any ``member_*`` folder with a checkpoint that the registry has never seen is added here, so networks that
    were copied from the cluster need no registration.
``archived``
    Where a network went, and the class it left::

        {"name": "member_02", "archived_at": "...", "zip": "models/…zip", "commit": "abc1234",
         "class": "member"}

    Its name is never used again: a folder that reappears, for example through the mirror, stays archived.
    Entries without ``class`` are members.
``universal``
    The EuclidPOLISH networks (:func:`is_universal_origin`). They share folders and names with the active
    ones, but :func:`active_member_dirs` and :func:`regime_labels` leave them out. A pull registers the name
    before it copies, so the arriving folder is never taken for an active network, and removes it again if the
    copy fails (:func:`remove_universal_entry`). An entry stays when its folder is missing.
``production``
    The universal model that the console and the evaluations call ``production``. Without it there is none.
    It can be neither archived nor unregistered.

One lock guards every change of the file, because the jobs of the console are threads. Reading can change it
too, when it finds a new folder.

This module imports without TensorFlow.
"""

from __future__ import annotations

import glob
import os
import re
import threading
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from euclid_polish.config import Config
from euclid_polish.inference.spec import read_json_object
from euclid_polish.io.damaged import DamagedFileError
from euclid_polish.training.origin import checkpoint_exists, read_origin
from euclid_polish_lab.tracking._utils import write_json

_MEMBER_GLOB = "member_*"
REGISTRY_FILENAME = "ensemble_registry.json"
_MEMBER_SPELLING = re.compile(r"^(?:member_)?(\d{1,6})(?:·psnr)?$")

#: Tombstone ``class`` values: an active member or a universal model.
MEMBER_CLASS = "member"
UNIVERSAL_CLASS = "universal"
#: The registry key of the production pointer (see the module docstring).
PRODUCTION_KEY = "production"

#: Guards every change of the registry file.
_LOCK = threading.Lock()


def member_name(label: str) -> str:
    """Return the folder name of a network: ``"member_196"`` for ``"196"``, ``"196·psnr"`` or itself.

    Raises
    ------
    ValueError
        For anything else.
    """
    m = _MEMBER_SPELLING.fullmatch(str(label).strip())
    if m is None:
        raise ValueError(f"not a member name or label: {label!r}")
    return f"member_{int(m.group(1)):02d}"


def member_label(name: str) -> str:
    """Return the label of a network, ``"196·psnr"``, from any spelling of :func:`member_name`."""
    return member_name(name).removeprefix("member_") + "·psnr"


def member_is_starless(member_dir: str) -> bool:
    """Return whether the ``origin.json`` of a network says that its target leaves the stars out."""
    return bool(read_origin(member_dir).get("starless", False))


def listed_as_starless(member_dir: str) -> bool:
    """Return :func:`member_is_starless` for a list of networks.

    A network whose ``origin.json`` cannot be read counts as one with stars. It stays in the list, which can
    say what is wrong with it, and loading it raises the error.
    """
    try:
        return member_is_starless(member_dir)
    except (DamagedFileError, OSError):
        return False


def is_universal_origin(origin: Mapping[str, Any] | None) -> bool:
    """Return whether a record describes a universal model: several input knees and one output image.

    Parameters
    ----------
    origin : mapping or None
        An ``origin.json``, or a ``member_spec`` entry of the job records, where ``learn_output_knee`` is the
        learned output knee.
    """
    if not isinstance(origin, Mapping):
        return False
    knees = origin.get("asinh_knees")
    if not (isinstance(knees, Sequence) and not isinstance(knees, str) and len(knees) > 0):
        return False
    return (origin.get("output_knee") is not None
            or bool(origin.get("learned_output_knee"))
            or bool(origin.get("learn_output_knee")))


def default_ensemble_dir() -> str:
    """Return the folder of the networks, ``<ckpt parent>/ensemble``."""
    return os.path.join(
        os.path.dirname(Config.DEFAULT_CHECKPOINT_DIR.rstrip("/")) or ".",
        "ensemble")


def checkpoint_name(folder: str) -> str | None:
    """The checkpoint that the ``checkpoint`` manifest of ``folder`` names, such as ``ckpt-21``; None
    without a manifest or without the index file of that checkpoint. Reads no checkpoint and needs no
    TensorFlow."""
    manifest = os.path.join(folder, "checkpoint")
    if not os.path.isfile(manifest):
        return None
    with open(manifest) as f:
        for line in f:
            m = re.match(r'model_checkpoint_path:\s*"(.+)"', line.strip())
            if m:
                name = os.path.basename(m.group(1))
                return name if os.path.isfile(os.path.join(folder, f"{name}.index")) else None
    return None


def member_fingerprint(mdir: str) -> str | None:
    """Return a text that changes exactly when the weights of a network change, None without a checkpoint.

    ``<checkpoint>:<bytes>:<time of the index file>``. Further training saves a checkpoint with a new name,
    and copying with rsync keeps the times. Results of a network are cached under it.
    """
    name = checkpoint_name(mdir)
    if name is None:
        return None
    index = os.path.join(mdir, f"{name}.index")
    total = 0
    for fn in os.listdir(mdir):
        if fn == f"{name}.index" or re.fullmatch(
                re.escape(name) + r"\.data-\d+-of-\d+", fn):
            total += os.path.getsize(os.path.join(mdir, fn))
    return f"{name}:{total}:{int(os.path.getmtime(index))}"


def member_fingerprints(base_dir: str, labels: Iterable[str]) -> dict[str, str | None]:
    """``{label: member_fingerprint}`` for member labels (``"196·psnr"`` →
    ``<base_dir>/member_196``); ``None`` for a member without a checkpoint."""
    return {str(label): member_fingerprint(os.path.join(base_dir, member_name(label))) for label in labels}


def registry_path(base_dir: str) -> str:
    parent = os.path.dirname(os.path.abspath(base_dir).rstrip("/")) or "."
    return os.path.join(parent, REGISTRY_FILENAME)


def _member_dirs_on_disk(base_dir: str) -> list[str]:
    return sorted(
        d for d in glob.glob(os.path.join(base_dir, _MEMBER_GLOB))
        if checkpoint_exists(d))


def _tombstoned(reg: Mapping[str, Any]) -> set[str]:
    return {str(t.get("name")) for t in reg["archived"]}


def _production_entry(raw: Any) -> dict[str, Any] | None:
    """The stored production pointer when well formed (``{"name": ...}``)."""
    if not isinstance(raw, Mapping) or not _MEMBER_SPELLING.fullmatch(str(raw.get("name") or "")):
        return None
    return {"name": member_name(str(raw["name"])), "set_at": raw.get("set_at")}


def _read_registry(base_dir: str) -> dict[str, Any]:
    """The stored registry, ``{}`` if there is none yet. A damaged one raises DamagedFileError: the next write
    would replace it, and only this file knows the universal models, the archive and the production model."""
    try:
        return read_json_object(Path(registry_path(base_dir)))
    except FileNotFoundError:
        return {}


def _load_locked(base_dir: str) -> dict[str, Any]:
    """:func:`load_registry` for a caller already holding :data:`_LOCK`."""
    reg = _read_registry(base_dir)
    active = [str(n) for n in reg.get("active", [])]
    archived = list(reg.get("archived", []))
    tombstoned = {str(t.get("name")) for t in archived}
    listed = [str(n) for n in reg.get("universal") or []]
    # One class per name: a tombstone is permanent and an active member
    # outranks a universal registration (only a hand edit makes either clash).
    universal = sorted(set(listed) - set(active) - tombstoned)
    changed = universal != listed
    seen = set(active) | tombstoned | set(universal)
    on_disk = {os.path.basename(d) for d in _member_dirs_on_disk(base_dir)}
    for name in sorted(on_disk - seen):          # bootstrap new members
        active.append(name)
        changed = True
    kept = [n for n in active if n in on_disk]   # drop vanished actives
    if kept != active:
        active, changed = kept, True
    # Universal entries are never dropped for a missing dir: the pull
    # registers before its rsync, and the mirror may delete the dir.
    out: dict[str, Any] = {"active": sorted(active), "archived": archived, "universal": universal}
    production = _production_entry(reg.get(PRODUCTION_KEY))
    if production is not None:
        out[PRODUCTION_KEY] = production         # carried through every write
    if changed and (on_disk or archived or universal):
        write_json(registry_path(base_dir), out)
    return out


def load_registry(base_dir: str) -> dict[str, Any]:
    """Load + bootstrap the registry; persists any change it makes. Always
    returns ``{"active", "archived", "universal"}`` (plus ``production`` when
    set); a write always carries all of them. Raises
    :class:`~euclid_polish.io.damaged.DamagedFileError` for a damaged file."""
    with _LOCK:
        return _load_locked(base_dir)


def production_name(base_dir: str) -> str | None:
    """The universal model named production (``"member_238"``), or ``None``
    when no model is production. The name is returned even
    when it is no longer a loadable universal model, so callers report why
    production is unavailable instead of silently using something else."""
    entry = load_registry(base_dir).get(PRODUCTION_KEY)
    return str(entry["name"]) if entry else None


def set_production(base_dir: str, name: str | None) -> str | None:
    """Make the registered universal model ``name`` (any :func:`member_name`
    spelling) production, or clear the pointer (``None``). Returns the stored name. Raises
    :class:`ValueError` for a name that is not a registered universal model
    with a checkpoint on disk."""
    with _LOCK:
        reg = _load_locked(base_dir)
        if name is None:
            reg.pop(PRODUCTION_KEY, None)
        else:
            name = member_name(name)
            if name not in reg["universal"]:
                raise ValueError(f"{name} is not a registered universal model")
            if not checkpoint_exists(os.path.join(base_dir, name)):
                raise ValueError(f"{name} has no checkpoint on disk")
            reg[PRODUCTION_KEY] = {"name": name,
                                   "set_at": datetime.now(UTC).isoformat(timespec="seconds")}
        write_json(registry_path(base_dir), reg)
    return name


def active_member_dirs(base_dir: str) -> list[str]:
    return [os.path.join(base_dir, n)
            for n in load_registry(base_dir)["active"]]


def regime_labels(base_dir: str, starless: bool) -> list[str]:
    """Labels (``NN·psnr``) of the active members with a checkpoint whose target leaves the stars out
    (``starless``) or keeps them, in the order of the registry. Only the latter can be loaded."""
    out = []
    for d in active_member_dirs(base_dir):
        if (checkpoint_exists(d)
                and listed_as_starless(d) == bool(starless)):
            out.append(os.path.basename(d).removeprefix("member_") + "·psnr")
    return out


def universal_names(base_dir: str) -> list[str]:
    """Every registered universal model (sorted), whether or not its dir is
    on disk yet."""
    return list(load_registry(base_dir)["universal"])


def universal_member_dirs(base_dir: str) -> list[str]:
    """The loadable universal models: registered ∩ dir exists ∩ has a
    checkpoint, in name order. Never part of :func:`active_member_dirs`."""
    out = []
    for n in universal_names(base_dir):
        d = os.path.join(base_dir, n)
        if checkpoint_exists(d):
            out.append(d)
    return out


def add_universal_entry(base_dir: str, name: str) -> str:
    """Register ``name`` (any :func:`member_name` spelling) as a universal
    model and return its normalized name. Idempotent (no write when already
    registered). Call it BEFORE the pull's rsync so the arriving dir is never
    adopted into the active list. Raises :class:`ValueError` for a
    malformed name, an active member or a tombstoned name (archived
    names are never reused)."""
    name = member_name(name)
    with _LOCK:
        reg = _load_locked(base_dir)
        if name in reg["active"]:
            raise ValueError(f"{name} is registered as an active member, not as a universal model")
        if name in _tombstoned(reg):
            raise ValueError(f"{name} is archived (tombstoned)")
        if name not in reg["universal"]:
            reg["universal"] = sorted([*reg["universal"], name])
            write_json(registry_path(base_dir), reg)
    return name


def remove_universal_entry(base_dir: str, name: str) -> str:
    """Unregister a universal model (any :func:`member_name` spelling) and
    return its normalized name — the rollback of a pull whose rsync failed
    after :func:`add_universal_entry`. Raises :class:`ValueError` for a
    malformed name or one that is not a registered universal model (an
    active member, a tombstone or an unknown name is never touched). The
    caller makes sure no checkpoint of it is left on disk first, or the
    bootstrap would activate that dir."""
    name = member_name(name)
    with _LOCK:
        reg = _load_locked(base_dir)
        if name not in reg["universal"]:
            raise ValueError(f"{name} is not a registered universal model")
        _refuse_production(reg, name)
        reg["universal"] = [n for n in reg["universal"] if n != name]
        write_json(registry_path(base_dir), reg)
    return name


def _refuse_production(reg: Mapping[str, Any], name: str) -> None:
    if (reg.get(PRODUCTION_KEY) or {}).get("name") == name:
        raise ValueError(f"{name} is the production model — make another model "
                         "production first")


def tombstone_class(tombstone: Mapping[str, Any]) -> str:
    """The class a tombstone left: :data:`UNIVERSAL_CLASS` or
    :data:`MEMBER_CLASS` (tombstones predating the key are members)."""
    return UNIVERSAL_CLASS if tombstone.get("class") == UNIVERSAL_CLASS else MEMBER_CLASS


def _member_index(name: str) -> int | None:
    tail = str(name).removeprefix("member_")
    return int(tail) if tail.isdigit() else None


def next_member_names(base_dir: str, k: int) -> list[str]:
    """Return ``k`` consecutive member names that no network has or had.

    They follow the highest index of the registry and of the folders on disk. Archived names count, because
    the registry ignores a folder that has one. Universal models count before their folder is pulled. The
    console calls this when it submits a job, and gives the job the names.
    """
    reg = load_registry(base_dir)
    names = set(reg["active"]) | _tombstoned(reg) | set(reg["universal"])
    names |= {os.path.basename(d)
              for d in glob.glob(os.path.join(base_dir, _MEMBER_GLOB))}
    used = [i for i in (_member_index(n) for n in names) if i is not None]
    start = (max(used) + 1) if used else 0
    return [f"member_{i:02d}" for i in range(start, start + int(k))]


def archive_member_entry(base_dir: str, name: str, *, zip_path: str,
                         commit: str | None) -> dict[str, Any]:
    """Move ``name`` — an active member or a universal model — to an archived
    tombstone recording its ``class``. Returns the registry."""
    with _LOCK:
        reg = _load_locked(base_dir)
        _refuse_production(reg, name)
        if name in reg["active"]:
            key, cls = "active", MEMBER_CLASS
        elif name in reg["universal"]:
            key, cls = "universal", UNIVERSAL_CLASS
        else:
            raise ValueError(f"{name!r} is neither an active member nor a universal model")
        reg[key] = [n for n in reg[key] if n != name]
        reg["archived"].append({
            "name": name,
            "archived_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "zip": zip_path,
            "commit": commit,
            "class": cls,
        })
        write_json(registry_path(base_dir), reg)
    return reg


def restore_member_entry(base_dir: str, name: str) -> dict[str, Any]:
    """Move an archived tombstone back into the class it left — ``active`` for
    a member, ``universal`` for a universal model (the inverse of
    :func:`archive_member_entry`). The member directory must already be back
    on disk with a checkpoint, else the bootstrap would drop it again."""
    name = member_name(name)
    with _LOCK:
        reg = _load_locked(base_dir)
        if name in reg["active"]:
            raise ValueError(f"{name} is already active")
        if name in reg["universal"]:
            raise ValueError(f"{name} is already a universal model")
        tomb = next((t for t in reg["archived"] if str(t.get("name")) == name), None)
        if tomb is None:
            raise ValueError(f"{name} is not archived")
        d = os.path.join(base_dir, name)
        if not checkpoint_exists(d):
            raise ValueError(f"{name} has no checkpoint on disk at {d}")
        reg["archived"] = [t for t in reg["archived"] if str(t.get("name")) != name]
        key = "universal" if tombstone_class(tomb) == UNIVERSAL_CLASS else "active"
        reg[key] = sorted([*reg[key], name])
        write_json(registry_path(base_dir), reg)
    return reg


def _campaign_dirs(tracking_root: str) -> list[tuple[str, str]]:
    """``(campaign, dir)`` for the active campaign then every archived one."""
    root = os.path.abspath(tracking_root)
    out = [("current", os.path.join(root, "current"))]
    archive = os.path.join(root, "archive")
    if os.path.isdir(archive):
        out += [(n, os.path.join(archive, n)) for n in sorted(os.listdir(archive))
                if os.path.isdir(os.path.join(archive, n))]
    return out


def find_archived_zip(tombstone: dict[str, Any], tracking_root: str
                      ) -> tuple[str, str] | None:
    """``(campaign, abs zip path)`` of a tombstone's archive zip, or ``None``.

    The tombstone records the zip relative to the campaign that was active
    when the member was archived (``models/<file>.zip``), not which campaign;
    campaigns are saved into ``archive/<slug>`` later, so every campaign's
    ``models/`` is searched (the active one first). Only the file NAME is
    used, so a crafted tombstone can never point outside the tracking tree."""
    rel = str(tombstone.get("zip") or "").replace("\\", "/")
    fname = os.path.basename(rel)
    if not fname.endswith(".zip") or rel not in (fname, f"models/{fname}"):
        return None
    for campaign, d in _campaign_dirs(tracking_root):
        path = os.path.join(d, "models", fname)
        if os.path.isfile(path):
            return campaign, path
    return None


def archived_members(base_dir: str, tracking_root: str | None = None
                     ) -> list[dict[str, Any]]:
    """The tombstones, newest first, each with where its zip is now:
    ``zip_found``, ``zip_path`` (absolute or ``None``), ``campaign`` and
    ``size_bytes`` — the archived table of Models › Universal and the restore
    action read this."""
    root = tracking_root or Config.TRACKING_DIR
    rows = []
    for t in load_registry(base_dir)["archived"]:
        found = find_archived_zip(t, root)
        size = None
        if found is not None:
            try:
                size = os.path.getsize(found[1])
            except OSError:
                found = None
        rows.append({**t, "zip_found": found is not None,
                     "zip_path": found[1] if found else None,
                     "campaign": found[0] if found else None,
                     "size_bytes": size})
    rows.sort(key=lambda r: str(r.get("archived_at") or ""), reverse=True)
    return rows
