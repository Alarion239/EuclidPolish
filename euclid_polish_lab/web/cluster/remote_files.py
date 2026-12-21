"""Looking at files on the cluster: what fills the storage, and the directory browser."""

from __future__ import annotations

import shlex
import subprocess
from typing import Any

from euclid_polish_lab.web import fasrc_fetcher
from euclid_polish_lab.web.errors import Refused
from euclid_polish_lab.web.fasrc_config import FasrcConfig
from euclid_polish_lab.web.remote import SSHError, SSHRunner

#: The browser lists at most this many entries of a directory.
_MAX_ENTRIES = 2000
_INSPECTABLE_SUFFIXES = (".fits", ".fits.gz", ".fit", ".fz")
_KINDS = {"d": "dir", "f": "file", "l": "link"}
_KIND_ORDER = {"dir": 0, "link": 1, "file": 2, "other": 3}


def storage(ssh: SSHRunner, cfg: FasrcConfig) -> dict[str, Any]:
    """Sizes of the data directories, the TFRecord files and the files of the checkpoint directory.

    ``-L`` follows links, because large directories are links into the repository. A missing directory must
    not stop the command, hence the guards and ``exit 0``. ``timeout`` ends a slow part, and the rest still
    comes.
    """
    data, ckpt = shlex.quote(cfg.data_dir), shlex.quote(cfg.ckpt_dir)
    command = (
        f"{{ "
        f"  [ -d {data} ] && "
        f"    timeout 12 du -shL {data}/* 2>/dev/null | sort -k2 ; "
        f"  echo '---' ; "
        f"  [ -d {data} ] && "
        f"    timeout 8 find -L {data} -maxdepth 3 -type f "
        f"      -name '*.tfrecord' -printf '%p\\t%s\\n' 2>/dev/null ; "
        f"  echo '---' ; "
        f"  [ -d {ckpt} ] && "
        f"    timeout 8 find -L {ckpt} -maxdepth 2 -type f "
        f"      -printf '%p\\t%s\\t%TY-%Tm-%Td %TH:%TM\\n' 2>/dev/null ; "
        f"}}; exit 0")
    try:
        rc, out, err = ssh.run(command, timeout=32)
    except (subprocess.TimeoutExpired, SSHError):
        return {"ok": False, "error": "remote listing timed out — netscratch is slow right "
                                      "now; hit ↻ to retry."}
    if rc != 0:
        return {"ok": False, "error": f"remote du/find failed: {err.strip()}"}
    sizes, records, checkpoints = [
        [line for line in section.splitlines() if line.strip()]
        for section in [*out.split("---"), "", "", ""][:3]]
    return {
        "ok": True, "data_dir": cfg.data_dir, "ckpt_dir": cfg.ckpt_dir,
        "du": [line.split(None, 1) for line in sizes],
        "tfrecords": [{"path": path, "size": int(size) if size.isdigit() else 0}
                      for path, size in (_columns(line, 2) for line in records)],
        "checkpoints": [{"path": path, "size": int(size) if size.isdigit() else 0, "mtime": mtime}
                        for path, size, mtime in (_columns(line, 3) for line in checkpoints)],
    }


def _columns(line: str, count: int) -> list[str]:
    values = line.split("\t" if "\t" in line else None, count - 1)
    return values + [""] * (count - len(values))


def roots() -> dict[str, Any]:
    """The directories the browser starts from: data, checkpoints and logs."""
    return {"ok": True, "dir": None, "crumbs": [], "truncated": False,
            "entries": [{"name": root, "path": root, "type": "dir", "size": None, "mtime": None,
                         "inspectable": False} for root in fasrc_fetcher.allowed_remote_roots()]}


def directory(ssh: SSHRunner, path: str) -> dict[str, Any]:
    """The entries of one directory under the roots, directories first, and the way back up."""
    if not fasrc_fetcher.is_allowed_remote_path(path):
        raise Refused(f"not under the FASRC roots: {path}", 403)
    command = (f"find {shlex.quote(path)} -mindepth 1 -maxdepth 1 "
               f"-printf '%y|%s|%T@|%f\\n' 2>/dev/null | head -n {_MAX_ENTRIES + 1}")
    try:
        rc, out, err = ssh.run(command, timeout=20)
    except (subprocess.TimeoutExpired, SSHError) as exc:
        raise Refused(f"remote listing failed: {exc}", 502) from exc
    if rc != 0:
        raise Refused(err.strip() or "remote listing failed", 502)
    entries = [entry for line in out.splitlines() if (entry := _entry(path, line))]
    shown = sorted(entries[:_MAX_ENTRIES],
                   key=lambda entry: (_KIND_ORDER[entry["type"]], entry["name"].lower()))
    return {"ok": True, "dir": path, "crumbs": _crumbs(path), "entries": shown,
            "truncated": len(entries) > _MAX_ENTRIES}


def _entry(parent: str, line: str) -> dict[str, Any] | None:
    """One entry from ``type|size|time|name``; ``None`` for a line that is not one."""
    kind, _, rest = line.partition("|")
    size_text, _, rest = rest.partition("|")
    time_text, _, name = rest.partition("|")
    if not name:
        return None
    kind = _KINDS.get(kind, "other")
    try:
        size, mtime = int(size_text), float(time_text)
    except ValueError:
        size, mtime = None, None
    return {"name": name, "path": f"{parent}/{name}", "type": kind,
            "size": None if kind == "dir" else size, "mtime": mtime,
            "inspectable": kind == "file" and name.lower().endswith(_INSPECTABLE_SUFFIXES)}


def _crumbs(path: str) -> list[dict[str, str]]:
    root = next((root for root in fasrc_fetcher.allowed_remote_roots()
                 if path == root or path.startswith(root + "/")), None)
    if root is None:
        return []
    crumbs = [{"name": root, "path": root}]
    for part in filter(None, path[len(root):].split("/")):
        crumbs.append({"name": part, "path": f"{crumbs[-1]['path']}/{part}"})
    return crumbs
