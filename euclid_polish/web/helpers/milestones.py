"""Milestones of long runs, pulled from FASRC.

The library keeps, loads and scores them
(:mod:`~euclid_polish.eval.stored_models.milestones`,
:mod:`~euclid_polish.eval.stored_models.milestone_scores`); its functions
keep their names here for ``scripts/process_milestones.py`` and for analysis
scripts outside the package.
"""

from __future__ import annotations

import shlex

from euclid_polish.eval.stored_models.milestone_scores import read_scores, report_payload, score_milestone
from euclid_polish.eval.stored_models.milestones import (
    METADATA,
    load,
    local_members,
    local_root,
    local_steps,
    materialize,
    member_root,
    parse_spec,
    spec_for,
    step_dirname,
)
from euclid_polish.training.trainer import TRAINING_LOG_FILENAME
from euclid_polish.web import fasrc_config, remote
from euclid_polish.web.fasrc_mirror import remote_ensemble_dir

score = score_milestone


def pull(member: str) -> list[int]:
    """Copy ``member``'s milestones (and its metadata and training log) from
    FASRC; returns the steps that arrived new. Needs the FASRC connection."""
    ssh = remote.STATE.ssh
    if ssh is None:
        raise RuntimeError("not connected to FASRC")
    before = set(local_steps(member))
    base = f"{remote_ensemble_dir(fasrc_config.load()).rstrip('/')}/{member}"
    root = member_root(member)
    rc, out, err = ssh.run(f"test -d {shlex.quote(base + '/milestones')} && echo yes || echo no", timeout=60)
    if (out or "").strip() == "yes":
        rc, _out, err = ssh.rsync_pull(f"{base}/milestones/", str(root / "milestones"), timeout=1800)
        if rc != 0:
            raise RuntimeError(f"rsync of {member}/milestones failed: {err.strip()[:300]}")
    for name in (*METADATA, TRAINING_LOG_FILENAME):
        ssh.rsync_pull(f"{base}/{name}", str(root), timeout=600)
    return [s for s in local_steps(member) if s not in before]


__all__ = [
    "load",
    "local_members",
    "local_root",
    "local_steps",
    "materialize",
    "parse_spec",
    "pull",
    "read_scores",
    "report_payload",
    "score",
    "spec_for",
    "step_dirname",
]
