"""Reading one log file on the cluster: its end, a page of it, or the lines that hold a word."""

from __future__ import annotations

import shlex
from typing import Any

from euclid_polish_lab.web.errors import Refused
from euclid_polish_lab.web.fasrc_config import FasrcConfig
from euclid_polish_lab.web.remote import SSHRunner

#: A search returns at most this many lines.
_MAX_MATCHES = 500


def checked_path(cfg: FasrcConfig, path: str) -> str:
    """``path`` if it is a log below the log directory; it comes from the browser, so it is not trusted."""
    if not path:
        raise Refused("missing path")
    if not path.endswith((".out", ".err")):
        raise Refused("path must end in .out or .err")
    root = f"{cfg.repo_path}/{cfg.logs_subdir}/"
    if not path.startswith(root):
        raise Refused(f"path must live under {root}")
    if ".." in path.split("/"):
        raise Refused("bad path")
    return path


def search(ssh: SSHRunner, path: str, text: str) -> dict[str, Any]:
    """The numbered lines of the whole file that hold ``text``, in any case."""
    if not text:
        raise Refused("empty search")
    _rc, out, _err = ssh.run(
        f"grep -n -i -F -m {_MAX_MATCHES} -e {shlex.quote(text)} "
        f"{shlex.quote(path)} 2>/dev/null || true", timeout=20)
    numbered = [line.partition(":") for line in out.splitlines()]
    matches = [{"line": int(number), "text": line} for number, _, line in numbered if number.isdigit()]
    return {"ok": True, "path": path, "grep": text, "matches": matches,
            "truncated": len(matches) >= _MAX_MATCHES}


def page(ssh: SSHRunner, path: str, *, number: int, size: int) -> dict[str, Any]:
    """``size`` lines, counted from the end of the file: page 0 has the newest lines."""
    quoted = shlex.quote(path)
    _rc, count, _err = ssh.run(f"[ -f {quoted} ] && wc -l < {quoted} || echo 0", timeout=15)
    try:
        total = int(count.split()[0])
    except (ValueError, IndexError):
        total = 0
    end = total - number * size
    start = max(1, end - size + 1)
    if end < 1:
        content, start, end = "", 0, 0
    else:
        # ``q`` after the last line spares reading the rest of a long file.
        _rc, content, _err = ssh.run(
            f"sed -n '{start},{end}p;{end}q' {quoted} 2>/dev/null || true", timeout=20)
    return {"ok": True, "path": path, "page": number, "page_size": size, "total_lines": total,
            "start_line": start, "end_line": end, "has_older": start > 1, "has_newer": number > 0,
            "content": content}


def tail(ssh: SSHRunner, path: str, lines: int) -> dict[str, Any]:
    """The last ``lines`` lines."""
    quoted = shlex.quote(path)
    rc, out, _err = ssh.run(
        f"{{ [ -f {quoted} ] && "
        f"  tail -n {lines} {quoted} 2>/dev/null || true ; "
        f"}}; exit 0", timeout=20)
    if rc != 0:
        raise Refused("ssh tail failed", 500)
    return {"ok": True, "path": path, "lines": lines, "content": out}
