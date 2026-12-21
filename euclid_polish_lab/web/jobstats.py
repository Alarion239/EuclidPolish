"""FASRC ``jobstats`` client and text-report parser.

FASRC exposes Jobstats as a login-node command rather than an HTTP API.  The
command produces a human-readable report with the authoritative job-scoped
CPU, CPU-memory, GPU, and GPU-memory aggregates.  This module keeps the
format-specific parsing isolated from the job lifecycle code and returns the
same flat-stat shape that :mod:`euclid_polish_lab.web.sacct` uses.

The parser is deliberately tolerant: Jobstats output varies slightly between
versions and cluster configurations, and a missing optional section should
not discard the overall utilization values.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from datetime import UTC, datetime
from typing import Any

from euclid_polish_lab.web.cluster.durations import parse_duration_s
from euclid_polish_lab.web.remote import SSHError, SSHRunner


def build_jobstats_command(jobid: str, *, cluster: str | None = None) -> str:
    """Return the shell command used to request one Jobstats report."""
    command = f"jobstats {shlex.quote(str(jobid))}"
    if cluster:
        command += f" -c {shlex.quote(str(cluster))}"
    return command


def fetch_jobstats_stats(
    ssh: SSHRunner,
    jobid: str,
    *,
    cluster: str | None = None,
    timeout: int = 30,
) -> dict[str, Any] | None:
    """Fetch and parse a Jobstats report, or return ``None`` on failure."""
    if not ssh.is_connected():
        return None
    try:
        rc, out, _err = ssh.run(
            build_jobstats_command(jobid, cluster=cluster), timeout=timeout,
        )
    except (subprocess.TimeoutExpired, SSHError):
        return None
    if rc != 0 or not out.strip():
        return None
    stats = parse_jobstats_output(out)
    if not stats:
        return None
    stats["accounting_source"] = "jobstats"
    stats["jobstats_collected_at"] = _utc_now_iso()
    return stats


#: The overall values: the column, and how its line starts.
_TEXT_LINES = {
    "state": "State:",
    "jobstats_cluster": "Cluster:",
    "jobstats_job_name": "Job Name:",
    "jobstats_qos_partition": "QOS/Partition:",
    "jobstats_started_at": "Start Time:",
}
_COUNT_LINES = {"alloc_cpus": "CPU Cores:", "alloc_gpus": "GPUs:", "jobstats_nodes": "Nodes:"}
_DURATION_LINES = {"elapsed_seconds": "Run Time:", "jobstats_time_limit_seconds": "Time Limit:"}
_PERCENT_BARS = {
    "jobstats_cpu_util": "CPU utilization",
    "jobstats_cpu_memory_util": "CPU memory usage",
    "jobstats_gpu_util": "GPU utilization",
    "jobstats_gpu_memory_util": "GPU memory usage",
}


def parse_jobstats_output(text: str) -> dict[str, Any]:
    """The values of a report, or ``{}`` for a text that is not one.

    Values of Jobstats alone have names that start with ``jobstats_``; the others have the names of
    :class:`~euclid_polish_lab.observability.job_log.JobRecord`. The tables per node are stored as JSON, and a
    missing overall value is computed from them.
    """
    if "Slurm Job Statistics" not in text:
        return {}
    lines = text.splitlines()
    out = {**_overall(lines), **_usage_bars(lines)}

    cpus = _cpu_nodes(lines)
    cpu_memory = _cpu_memory_nodes(lines)
    gpus = _gpu_nodes(lines)
    gpu_memory = _gpu_memory_nodes(lines)
    for column, table in (("jobstats_cpu_nodes_json", cpus), ("jobstats_cpu_memory_nodes_json", cpu_memory),
                          ("jobstats_gpu_nodes_json", gpus), ("jobstats_gpu_memory_nodes_json", gpu_memory),
                          ("jobstats_notes_json", _parse_notes(lines))):
        if table:
            out[column] = json.dumps(table, ensure_ascii=False, separators=(",", ":"))
    if cpus:
        out.setdefault("jobstats_cpu_util", sum(node["efficiency_percent"] for node in cpus) / len(cpus))
    if gpus:
        out.setdefault("jobstats_gpu_util", sum(gpu["util_percent"] for gpu in gpus) / len(gpus))
    for prefix, table, total_name, total_key in (
            ("jobstats_cpu_memory", cpu_memory, "alloc", "allocated_mb"),
            ("jobstats_gpu_memory", gpu_memory, "total", "total_mb")):
        used = sum(row["used_mb"] or 0.0 for row in table)
        total = sum(row[total_key] or 0.0 for row in table)
        if total > 0:
            out[f"{prefix}_used_mb"] = used
            out[f"{prefix}_{total_name}_mb"] = total
            out.setdefault(f"{prefix}_util", 100.0 * used / total)
    return out if out.get("state") or "jobstats_cpu_util" in out else {}


def _overall(lines: list[str]) -> dict[str, Any]:
    """The values that stand on a line of their own."""
    def value_of(label: str) -> str | None:
        found = (line.strip().removeprefix(label).strip() for line in lines
                 if line.strip().startswith(label))
        return next(filter(None, found), None)

    out: dict[str, Any] = {}
    for column, label in _TEXT_LINES.items():
        if (value := value_of(label)) is not None:
            out[column] = value
    for column, label in _COUNT_LINES.items():
        if count := re.match(r"\d+", value_of(label) or ""):
            out[column] = int(count.group())
    if (memory := value_of("CPU Memory:")) is not None and (size := re.match(r"[^\s(]+", memory)):
        out["alloc_memory_mb"] = _parse_size_mb(size.group())
    for column, label in _DURATION_LINES.items():
        if (value := value_of(label)) is not None:
            out[column] = parse_duration_s(value)
    return out


def _usage_bars(lines: list[str]) -> dict[str, float]:
    """The bars of the overall use, such as ``GPU utilization  [|||||  74%]``."""
    out = {}
    for column, label in _PERCENT_BARS.items():
        bar = re.compile(rf"\s*{label}\s*\[[^\]]*?([0-9]+(?:\.[0-9]+)?)%\]")
        found = next(filter(None, map(bar.match, lines)), None)
        if found:
            out[column] = float(found.group(1))
    return out


def _table(lines: list[str], title: str, end: str, row: str) -> list[re.Match[str]]:
    """The lines of one table per node that look like ``row``; it runs from its title to the next one."""
    stripped = [line.strip() for line in lines]
    start = next((i for i, line in enumerate(stripped) if line.startswith(title)), len(stripped))
    stop = next((i for i, line in enumerate(stripped) if i > start and line.startswith(end)), len(stripped))
    return [match for line in stripped[start + 1:stop] if (match := re.match(row, line))]


def _cpu_nodes(lines: list[str]) -> list[dict[str, Any]]:
    return [{"node": row[1], "used_seconds": parse_duration_s(row[2]),
             "allocated_seconds": parse_duration_s(row[3]), "efficiency_percent": float(row[4])}
            for row in _table(lines, "CPU utilization per node", "CPU memory usage per node",
                              r"(\S+):\s*(\S+)/(\S+)\s+\(efficiency=([0-9.]+)%\)")]


def _cpu_memory_nodes(lines: list[str]) -> list[dict[str, Any]]:
    return [{"node": row[1], "used_mb": _parse_size_mb(row[2]), "allocated_mb": _parse_size_mb(row[3])}
            for row in _table(lines, "CPU memory usage per node", "GPU utilization per node",
                              r"(\S+):\s*(\S+)/(\S+)\s+\(")]


def _gpu_nodes(lines: list[str]) -> list[dict[str, Any]]:
    return [{"node": row[1], "gpu": row[2], "util_percent": float(row[3])}
            for row in _table(lines, "GPU utilization per node", "GPU memory usage per node",
                              r"(\S+)\s+\((GPU\s+[^)]+)\):\s*([0-9.]+)%")]


def _gpu_memory_nodes(lines: list[str]) -> list[dict[str, Any]]:
    return [{"node": row[1], "gpu": row[2], "used_mb": _parse_size_mb(row[3]),
             "total_mb": _parse_size_mb(row[4]), "util_percent": float(row[5])}
            for row in _table(lines, "GPU memory usage per node", "Notes",
                              r"(\S+)\s+\((GPU\s+[^)]+)\):\s*(\S+)/(\S+)\s+\(([0-9.]+)%\)")]


def _parse_notes(lines: list[str]) -> list[str]:
    notes: list[str] = []
    in_section = False
    for line in lines:
        if line.strip() == "Notes":
            in_section = True
            continue
        if not in_section:
            continue
        stripped = line.strip()
        if stripped.startswith("*"):
            notes.append(stripped[1:].strip())
        elif notes and stripped and not set(stripped) <= {"="}:
            notes[-1] += " " + stripped
    return notes


_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?i?B?)?\s*$", re.I)
_SIZE_MB = {"": 1 / 1024 / 1024, "B": 1 / 1024 / 1024,
            "K": 1 / 1024, "KB": 1 / 1024, "KIB": 1 / 1024,
            "M": 1, "MB": 1, "MIB": 1,
            "G": 1024, "GB": 1024, "GIB": 1024,
            "T": 1024 * 1024, "TB": 1024 * 1024, "TIB": 1024 * 1024}


def _parse_size_mb(value: str) -> float | None:
    match = _SIZE_RE.match(str(value))
    if not match:
        return None
    return float(match.group(1)) * _SIZE_MB.get((match.group(2) or "").upper(), 1.0)


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
