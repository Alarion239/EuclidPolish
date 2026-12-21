"""The repository on the cluster: its commit, ``git pull``, and the links to its data."""

from __future__ import annotations

import shlex
from typing import Any

from euclid_polish_lab.web import git_ops
from euclid_polish_lab.web.errors import Refused
from euclid_polish_lab.web.fasrc_config import FasrcConfig
from euclid_polish_lab.web.remote import SSHRunner

_CHANGED_MARK = "__CHANGED__"
#: Data that lasts longer in the repository's ``data/`` than in the purged ``data_dir``. The PSFs come with
#: git, the COSMOS catalog is uploaded by hand.
_DURABLE_DATA = ("euclid_psf", "COSMOS2025")


def git_status(ssh: SSHRunner, cfg: FasrcConfig) -> dict[str, Any]:
    """Branch, commits ahead of and behind the upstream, last commit and changed files of the checkout, and
    how its commit relates to the one on this computer. Everything is asked in one command."""
    rc, out, err = ssh.run(
        f"cd {shlex.quote(cfg.repo_path)} && "
        f"git rev-parse --abbrev-ref HEAD && "
        f"git fetch --quiet; "
        f"(git rev-list --left-right --count HEAD...@{{u}} 2>/dev/null || echo '0 0') && "
        f"git rev-parse HEAD && "
        f"git log -1 --pretty=format:'%h%x09%s%x09%cr' && echo && "
        f"git status --porcelain 2>/dev/null | head -n 50", timeout=30)
    if rc != 0:
        raise Refused(err.strip() or out.strip(), 500)
    lines = out.strip("\n").splitlines()
    branch, counts, head, last = [*lines[:4], *[""] * (4 - len(lines))]
    ahead, behind = [int(n) if n.isdigit() else 0 for n in [*counts.split(), "0", "0"][:2]]
    commit = last.split("\t", 2)
    dirty = [line for line in lines[4:] if line.strip()]
    local_head = git_ops.head()
    return {"ok": True, "repo": cfg.repo_path, "branch": branch, "ahead": ahead, "behind": behind,
            "head": head.strip(), "local_head": local_head,
            "relation": git_ops.relation(local_head, head.strip()),
            "dirty": bool(dirty), "dirty_files": dirty,
            "last": (dict(zip(("hash", "subject", "relative"), commit, strict=True))
                     if len(commit) == 3 else {})}


def git_pull(ssh: SSHRunner, cfg: FasrcConfig) -> dict[str, Any]:
    """``git pull``, the files it changed, and whether the conda environment has to be updated."""
    rc, out, err = ssh.run(
        f"cd {shlex.quote(cfg.repo_path)} && "
        f"git pull --ff-only && "
        f"echo '{_CHANGED_MARK}' && "
        f"git diff --name-only ORIG_HEAD..HEAD 2>/dev/null || true", timeout=60)
    printed, mark, changes = out.partition(_CHANGED_MARK)
    changed = [line for line in changes.splitlines() if line.strip()]
    return {"ok": rc == 0,
            "stdout": (printed if mark else out + err).strip(),
            "changed_files": changed,
            "env_update_needed": any(path.endswith("environment.yml") for path in changed),
            "error": "" if rc == 0 else err.strip() or out.strip()}


def link_durable_data(ssh: SSHRunner, cfg: FasrcConfig) -> dict[str, Any]:
    """Point names in ``data_dir`` at the lasting copies in the repository. It can be repeated at any time,
    for example after a purge of ``data_dir``."""
    links = []
    for name in _DURABLE_DATA:
        source = f"{cfg.repo_path}/data/{name}"
        links.append(
            f"if [ -e {shlex.quote(source)} ]; then "
            f"  ln -sfn {shlex.quote(source)} {shlex.quote(name)} "
            f"    && echo 'linked: {name} -> {source}' "
            f"    || echo 'FAILED: ln -sfn {source} {name}'; "
            f"else "
            f"  echo 'MISSING source: {source} — upload via Globus first'; "
            f"fi")
    rc, out, err = ssh.run(
        f"mkdir -p {shlex.quote(cfg.data_dir)} && "
        f"cd {shlex.quote(cfg.data_dir)} && {{ "
        + " ; ".join(links)
        + "; echo '---'; ls -l . | head -40; }", timeout=20)
    return {"ok": rc == 0, "output": out.strip(), "error": err.strip() if rc != 0 else ""}
