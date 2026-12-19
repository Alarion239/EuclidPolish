"""Best-effort capture of the project's git commit for provenance records.

This lives in the provenance core, the lowest layer, so that tracking can import it: provenance must not
depend on tracking.
"""

from __future__ import annotations

import os
import subprocess
from typing import Any

# The checkout when the package runs in place; site-packages when it is installed.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# A file that git tracks in every checkout of this project.
_MARKER = "euclid_polish/__init__.py"


def capture_git(repo_root: str = _PROJECT_ROOT) -> dict[str, Any] | None:
    """Return the current commit of the EuclidPolish checkout at ``repo_root``.

    Git searches parent folders, so a package installed in an environment kept inside another project would
    find that project's repository. Its commit says nothing about this code, so only a repository whose top
    level is ``repo_root`` and which tracks the package counts.

    Parameters
    ----------
    repo_root : str, optional
        Folder that holds the ``euclid_polish`` package. Default: the one this file was loaded from.

    Returns
    -------
    dict or None
        Keys ``hash``, ``short``, ``branch`` and ``dirty``. None when ``repo_root`` is not a EuclidPolish
        checkout or git fails: a missing repository never stops a run.
    """
    def git(*args: str) -> str | None:
        done = subprocess.run(
            ["git", "-C", repo_root, *args],
            capture_output=True, text=True, timeout=10,
        )
        return done.stdout.strip() if done.returncode == 0 else None

    try:
        # An empty prefix means repo_root is itself the top level of the repository.
        if git("rev-parse", "--show-prefix") != "" or git("ls-files", "--", _MARKER) != _MARKER:
            return None
        head = git("rev-parse", "HEAD")
        if head is None:
            return None
        return {
            "hash":   head,
            "short":  git("rev-parse", "--short", "HEAD") or "",
            "branch": git("rev-parse", "--abbrev-ref", "HEAD") or "",
            "dirty":  bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.SubprocessError):
        return None
