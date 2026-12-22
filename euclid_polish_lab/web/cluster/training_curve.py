"""The validation curve of a training run, read from its log on the cluster."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import shlex
import subprocess
from typing import Any

from euclid_polish.observability.training_log import TrainingLog
from euclid_polish_lab.web.fasrc_config import FasrcConfig
from euclid_polish_lab.web.remote import SSHError, SSHRunner

#: The values of an evaluation and what stands for a missing one. A network of VIS alone has no PSNR for the
#: other bands.
_FIELDS = {"step": 0.0, "psnr_stretched": 0.0, "psnr_raw": 0.0, "loss": 0.0,
           "psnr_vis": None, "psnr_y_e": None, "psnr_j_e": None, "psnr_h_e": None}
#: What decides the best checkpoint of a run that measures it.
FULL_LOSS = "full_loss"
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
    return {"ok": True, "member": member, "records": rows}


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
    return [_values(row) for row in read_log(text)
            if started_at <= (_number(row.get("wall_time")) or 0.0) <= ended_at]


def read_log(text: str) -> list[dict[str, Any]]:
    """The rows of a log as they are written: a table, or one JSON object per line in old logs."""
    if text.lstrip().startswith("step,"):
        return list(csv.DictReader(io.StringIO(text.lstrip())))
    rows = []
    for line in text.splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            rows.append(json.loads(line))
    return [row for row in rows if isinstance(row, dict)]


def _values(row: dict[str, Any]) -> dict[str, float | int | None]:
    values = {}
    for field, missing in _FIELDS.items():
        number = _number(row.get(field))
        values[field] = missing if number is None else number
    if FULL_LOSS in row:                # a run that selects by its PSNR has no such column
        values[FULL_LOSS] = _number(row[FULL_LOSS])
    return {**values, "step": int(values["step"])}


def _number(cell: Any) -> float | None:
    try:
        return float(cell)
    except (TypeError, ValueError):
        return None


def _newest_member_log(ssh: SSHRunner, models_dir: str) -> str:
    try:
        _rc, out, _err = ssh.run(
            f"ls -t {shlex.quote(models_dir)}/member_*/"
            f"{shlex.quote(TrainingLog.FILENAME)} 2>/dev/null | head -n1; exit 0", timeout=15)
    except (subprocess.TimeoutExpired, SSHError):
        return ""
    return out.strip().partition("\n")[0].strip()
