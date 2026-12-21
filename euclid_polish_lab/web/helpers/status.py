"""The record files, the checkpoints and the images of ``data/vis`` on this machine."""

from __future__ import annotations

import os
from typing import Any

from euclid_polish.config import Config
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish_lab.eval.stored_models import locations
from euclid_polish_lab.web.helpers import sky_records
from euclid_polish_lab.web.helpers.paths import safe_relpath


def tfrecords_status(records_dir: str | None = None) -> dict[str, Any]:
    """List on-disk TFRecord files under ``records_dir``.

    Defaults to ``Config.RECORDS_DIR_V2`` (the locally-generated sky
    records) so existing callers stay unchanged; callers may pass their
    own dir to reuse this for FASRC-cached records.
    """
    d = records_dir or Config.RECORDS_DIR_V2
    out = {"dir": d, "files": []}
    if os.path.isdir(d):
        for fname in sorted(os.listdir(d)):
            full = os.path.join(d, fname)
            if not os.path.isfile(full):
                continue
            try:
                size_mb = os.path.getsize(full) / 1e6
            except OSError:
                size_mb = 0
            out["files"].append({"name": fname, "size_mb": round(size_mb, 1)})
    return out


def checkpoints_status() -> dict[str, Any]:
    """Every checkpoint file of the networks the registry lists on this machine:
    ``<ensemble>/member_NNN/`` and its subfolders, such as ``loss_best/``.

    Each entry carries its ``member`` and ``folder``, so a page can group the
    files and show where they are. Archived networks are not listed.
    """
    out: dict[str, Any] = {"dir": locations.ensemble_dir(), "files": []}
    for root in locations.registered_folders():
        member = os.path.basename(root)
        for dirpath, _dirs, files in os.walk(root):
            subdir = os.path.relpath(dirpath, root)
            subdir = "" if subdir == "." else subdir
            for fname in sorted(files):
                full = os.path.join(dirpath, fname)
                if os.path.isfile(full):
                    rel = os.path.join(subdir, fname) if subdir else fname
                    out["files"].append({
                        "name":    fname,
                        "rel":     rel,                       # loss_best/ckpt-11.index
                        "member":  member,                    # member_279
                        "subdir":  subdir,                    # "" (root) or "loss_best"
                        "folder":  os.path.normpath(dirpath),  # …/member_279/loss_best
                        "size_mb": round(os.path.getsize(full) / 1e6, 1),
                    })
    out["files"].sort(key=lambda f: (f["member"], f["subdir"], f["name"]))
    return out


def vis_pngs() -> list[dict[str, Any]]:
    """Recent PNGs under data/vis/, newest first.

    Each entry includes ``inspect_fits`` — a project-relative path to a
    same-stem ``.fits`` sibling if one exists. The Figures › Plates PNG
    gallery uses this to route the thumbnail click to Files
    (``/files?fits=…``) instead of just popping the raw PNG.
    """
    pngs: list[dict[str, Any]] = []
    if not os.path.isdir(Config.VIS_DIR):
        return pngs
    for dirpath, _, files in os.walk(Config.VIS_DIR):
        for fname in files:
            if not fname.lower().endswith(".png"):
                continue
            full = os.path.join(dirpath, fname)
            try:
                mtime = os.path.getmtime(full)
                size_kb = os.path.getsize(full) / 1024
            except OSError:
                continue
            rel = os.path.relpath(full, Config.VIS_DIR)
            inspect_fits = None
            stem = os.path.splitext(full)[0]
            for ext in (".fits", ".fit"):
                cand = stem + ext
                if os.path.isfile(cand):
                    inspect_fits = safe_relpath(os.path.realpath(cand))
                    break
            pngs.append({
                "rel":          rel,
                "mtime":        mtime,
                "size_kb":      round(size_kb, 1),
                "inspect_fits": inspect_fits,
            })
    pngs.sort(key=lambda d: d["mtime"], reverse=True)
    return pngs


def record_count(name: str, records_dir: str | None = None) -> int | None:
    """Records in a multi-band tfrecord (headers only, see
    :func:`sky_records.record_count`).

    Returns:
      * ``0``    — file does not exist
      * ``int``  — full record count
      * ``None`` — file present but partially corrupt (a truncated rsync, a
        bad header). Returning ``None`` instead of raising keeps callers from
        500-ing the whole response when one shard is bad.
    """
    return sky_records.record_count(tfrecord_path(records_dir or Config.RECORDS_DIR_V2, name))
