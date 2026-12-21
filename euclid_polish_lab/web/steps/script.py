"""The sbatch script of a cluster job."""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import Any

from euclid_polish_lab.web import fasrc_config
from euclid_polish_lab.web.cluster.login_node import conda_activate_snippet
from euclid_polish_lab.web.steps.resources import (
    StepResources,
)

_RULE = 'echo "============================================================"'

#: The ids of an array task, as SLURM writes them in ``#SBATCH`` lines and as the shell of the job sees them.
_TASK_IN_HEADER = "-%A_%a"
_TASK_IN_SHELL = "-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"


@dataclass(frozen=True)
class _Files:
    """Where a job writes, relative to the repository on the cluster."""

    log_dir: str
    job_name: str
    is_array: bool

    def in_header(self, ending: str) -> str:
        return f"{self.log_dir}/{self.job_name}{_TASK_IN_HEADER if self.is_array else ''}.{ending}"

    def in_shell(self, ending: str) -> str:
        return f"{self.log_dir}/{self.job_name}{_TASK_IN_SHELL if self.is_array else ''}.{ending}"


def render_sbatch_body(
    *,
    job_name:         str,
    relative_log_dir: str,
    resources:        StepResources,
    cfg:              fasrc_config.FasrcConfig,
    cmd_argv:         list[str],
    banner_line:      str,
    step_id:          str | None = None,
    conda_env_path:   str | None = None,
    array_shape:      tuple[int, int] | None = None,
    gpus_used:        int | None = None,
) -> dict[str, Any]:
    """The script of a job and the paths of its files. Every job of the console is written here.

    ``cmd_argv`` is what ``python -u`` runs; each word is quoted. ``banner_line`` is the first line the job
    prints. ``array_shape`` is the number of tasks and how many may run at once. ``gpus_used`` can be below
    ``resources.n_gpus`` (slices of a GPU asked for only because of their CPUs); then only the first ones
    stay visible to the program.

    The answer has the text (``body``), the paths of the files, the array's shape and ``entry``, the script
    in the repository that the job starts. The submission first looks whether ``entry`` is there, because a
    checkout that was not updated would otherwise fail only after the wait in the queue.
    """
    array_count, array_parallel = map(int, array_shape) if array_shape else (0, 0)
    files = _Files(relative_log_dir, job_name, is_array=array_count > 1)
    array = f"0-{array_count - 1}%{array_parallel}" if files.is_array else None
    sections = [
        _header(files, resources, array),
        _prologue(files, resources, banner_line),
        _environment(files, resources, cfg, conda_env_path or cfg.conda_env_path, gpus_used),
        _run(cmd_argv, step_id),
    ]
    starts_script = bool(cmd_argv) and cmd_argv[0].endswith(".py") and not cmd_argv[0].startswith("/")
    return {
        "body":   "\n\n".join("\n".join(lines) for lines in sections) + "\n",
        "script": f"{relative_log_dir}/{job_name}.sh",
        "out":    files.in_header("out"),
        "err":    files.in_header("err"),
        "events": files.in_header("events"),
        "exit":   files.in_header("exit"),
        "name":   job_name,
        "entry":  cmd_argv[0] if starts_script else None,
        "array_count": array_count,
        "array_parallelism": array_parallel,
    }


def _header(files: _Files, resources: StepResources, array: str | None) -> list[str]:
    """What the job asks SLURM for."""
    options = {
        "job-name": shlex.quote(files.job_name),
        "partition": shlex.quote(resources.partition),
        "gres": f"gpu:{int(resources.n_gpus)}" if int(resources.n_gpus) > 0 else None,
        "array": array,
        "cpus-per-task": int(resources.n_cpus),
        "mem": resources.memory,
        "time": resources.time_limit,
        "output": files.in_header("out"),
        "error": files.in_header("err"),
    }
    return ["#!/bin/bash",
            *(f"#SBATCH --{name}={value}" for name, value in options.items() if value is not None)]


def _prologue(files: _Files, resources: StepResources, banner_line: str) -> list[str]:
    """Leaves the exit code in a file whatever happens, and prints where and with what the job runs."""
    # The line stands between double quotes in the script.
    banner = banner_line.replace("\n", " ").replace('"', "").replace("'", "")[:240]
    return [
        "set -euo pipefail",
        'cd "$SLURM_SUBMIT_DIR"',
        'export PYTHONPATH="$(pwd):${PYTHONPATH:-}"',
        f"mkdir -p {files.log_dir}",
        f"__FASRC_EXIT_PATH__={files.in_shell('exit')}",
        """trap '__FASRC_RC__=$?; printf "%s\\n" "$__FASRC_RC__" > "$__FASRC_EXIT_PATH__"' EXIT""",
        "",
        _RULE,
        f'echo "{banner}"',
        'echo "Job id:   ${SLURM_JOB_ID:-local}"',
        'echo "Host:     $(hostname)"',
        'echo "Started:  $(date)"',
        'echo "Workdir:  $(pwd)"',
        f'echo "Resources: cpus={int(resources.n_cpus)} gpus={int(resources.n_gpus)} "\\',
        f'     "mem={resources.memory} time={resources.time_limit} "\\',
        f'     "partition={resources.partition}"',
        _RULE,
        "__FASRC_T0__=$(date +%s)",
    ]


def _environment(files: _Files, resources: StepResources, cfg: fasrc_config.FasrcConfig,
                 conda_env_path: str, gpus_used: int | None) -> list[str]:
    """The folders, the variables and the conda environment of the program."""
    return [
        f"export EUCLID_POLISH_DATA_DIR={shlex.quote(cfg.data_dir)}",
        f"export EUCLID_POLISH_CKPT_DIR={shlex.quote(cfg.ckpt_dir)}",
        f"export EUCLID_POLISH_TNG_STORE_DIR={shlex.quote(cfg.resolved_tng_store_dir())}",
        "# ``Reporter.from_env()`` reads this to open the per-job",
        "# structured events stream.",
        f"export EUCLID_POLISH_EVENTS_PATH={files.in_shell('events')}",
        "# The WebUI bar is driven by the Reporter, so silence every tqdm",
        "# progress bar in the job — otherwise they flood the .err log with",
        "# redundant ASCII frames. ``tqdm.write`` status lines (.out) stay.",
        "export TQDM_DISABLE=1",
        'mkdir -p "$EUCLID_POLISH_DATA_DIR" "$EUCLID_POLISH_CKPT_DIR"',
        "",
        "module purge",
        _visible_gpus(int(resources.n_gpus), gpus_used),
        conda_activate_snippet(conda_env_path, load_cuda=int(resources.n_gpus) > 0),
        "# ``module load`` puts the system (old) libstdc++ on LD_LIBRARY_PATH;",
        "# prepend the activated env's lib so its newer libstdc++ wins —",
        '# otherwise numpy/torch C-extensions fail with "GLIBCXX_3.4.xx not',
        '# found by /lib64/libstdc++.so.6".',
        'export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"',
    ]


def _visible_gpus(n_gpus: int, gpus_used: int | None) -> str:
    """The line that hides the GPUs the program must not use; empty when it uses all of them."""
    if n_gpus == 0:
        return 'export CUDA_VISIBLE_DEVICES=""'
    if gpus_used is not None and 0 < gpus_used < n_gpus:
        return ('export CUDA_VISIBLE_DEVICES="$(echo "${CUDA_VISIBLE_DEVICES:-}"'
                f' | cut -d, -f1-{gpus_used})"')
    return ""


def _run(cmd_argv: list[str], step_id: str | None) -> list[str]:
    """Runs the program, one argument per line, and prints how long it took."""
    command = " \\\n      ".join(shlex.quote(word) for word in cmd_argv)
    return [
        'echo "Python:  $(which python)"',
        f"python -u {command}",
        "",
        "__FASRC_T1__=$(date +%s)",
        "__FASRC_RUNTIME__=$((__FASRC_T1__ - __FASRC_T0__))",
        _RULE,
        'echo "Finished: $(date)"',
        'echo "RUNTIME_SECONDS=${__FASRC_RUNTIME__}"',
        *([f'echo "STEP_ID={step_id}"'] if step_id else []),
        _RULE,
    ]
