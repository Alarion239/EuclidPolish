"""The validation curve of a training run, read from its log on the cluster."""

from __future__ import annotations

import os
import shlex
import subprocess
from typing import Any

from euclid_polish.observability.training_log import TrainingLog
from euclid_polish.web import fasrc_log_parser
from euclid_polish.web.fasrc_config import FasrcConfig
from euclid_polish.web.remote import SSHError, SSHRunner

_FIELDS = ("step", "psnr_stretched", "psnr_raw", "loss", "psnr_vis", "psnr_y_e", "psnr_j_e", "psnr_h_e")
_MAX_POINTS = 600


def curve(ssh: SSHRunner, cfg: FasrcConfig, *, started_at: float, ended_at: float) -> dict[str, Any]:
    """The evaluations logged between two times, thinned to about 600 points with the newest kept.

    A log goes on over several runs, so the times pick out one. When the checkpoint directory has nothing in
    that time, the model whose log changed last is shown (``member``). No records yet is not an error.
    """
    base = cfg.ckpt_dir.rstrip("/")
    member = ""
    rows = _rows(ssh, started_at, ended_at, f"{base}/{TrainingLog.FILENAME}", f"{base}/training_log.jsonl")
    if not rows:
        newest = _newest_member_log(ssh, f"{os.path.dirname(base)}/ensemble")
        rows = _rows(ssh, started_at, ended_at, newest) if newest else []
        member = os.path.basename(os.path.dirname(newest)) if rows else ""
    if len(rows) > _MAX_POINTS:
        stride = (len(rows) + _MAX_POINTS - 1) // _MAX_POINTS
        rows = rows[::stride] + ([rows[-1]] if (len(rows) - 1) % stride else [])
    return {"ok": True, "member": member,
            "records": [{field: row.get(field) for field in _FIELDS} for row in rows]}


def _rows(ssh: SSHRunner, started_at: float, ended_at: float, *logs: str) -> list[dict[str, Any]]:
    """The records between the two times in the first of ``logs`` that exists."""
    reads = " elif".join(
        f" [ -f {log} ]; then head -n 50000 {log};" for log in map(shlex.quote, logs))
    try:
        rc, text, _err = ssh.run(f"{{ if{reads} fi ; }}; exit 0", timeout=30)
    except (subprocess.TimeoutExpired, SSHError):
        return []
    if rc != 0 or not text.strip():
        return []
    records = fasrc_log_parser.parse_training_log(text, max_records=10_000_000)
    return [record for record in records if started_at <= record.get("wall_time", 0.0) <= ended_at]


def _newest_member_log(ssh: SSHRunner, models_dir: str) -> str:
    try:
        _rc, out, _err = ssh.run(
            f"ls -t {shlex.quote(models_dir)}/member_*/"
            f"{shlex.quote(TrainingLog.FILENAME)} 2>/dev/null | head -n1; exit 0", timeout=15)
    except (subprocess.TimeoutExpired, SSHError):
        return ""
    return out.strip().partition("\n")[0].strip()
