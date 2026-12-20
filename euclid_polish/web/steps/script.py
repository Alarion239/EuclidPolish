"""The sbatch script of a cluster job."""

from __future__ import annotations

import shlex
import textwrap
from typing import Any

from euclid_polish.web import fasrc_config
from euclid_polish.web.cluster.login_node import conda_activate_snippet
from euclid_polish.web.steps.resources import (
    StepResources,
)


def render_sbatch_body(
    *,
    job_name:         str,
    relative_log_dir: str,
    resources:        StepResources,
    cfg:              fasrc_config.FasrcConfig,
    label:            str,
    cmd_argv:         list[str],
    banner_line:      str,
    step_id:          str | None = None,
    conda_env_path:   str | None = None,
    array_shape:      tuple[int, int] | None = None,
    gpus_used:        int | None = None,
) -> dict[str, Any]:
    """Render an sbatch script body + the relative log paths.

    Every FASRC job submitted from the UI runs through here — there is no
    other place a SLURM template should live.

    Parameters
    ----------
    cmd_argv :
        Tokens for the ``python -u …`` invocation. Each token is
        shell-quoted individually.
    banner_line :
        First echoed line inside the script (after the ``====`` rule).
        Caller picks the wording so log greps stay stable per step family.
    step_id :
        If given, an ``STEP_ID=…`` echo is emitted at the tail of the
        script.
    gpus_used :
        GPUs the program uses. When fewer than ``resources.n_gpus`` (MIG
        slices requested for their CPUs on ``GPU_TEST_PARTITION``), only
        the first ones stay visible.

    Returns
    -------
    dict
        ``{"body": str, "script": rel, "out": rel, "err": rel,
        "events": rel, "exit": rel, "name": str, "entry": rel | None,
        "array_count": int, "array_parallelism": int}``
    """
    script_rel = f"{relative_log_dir}/{job_name}.sh"
    array_count = int(array_shape[0]) if array_shape else 0
    array_parallel = int(array_shape[1]) if array_shape else 0
    array_suffix = "-%A_%a" if array_count > 1 else ""
    out_rel    = f"{relative_log_dir}/{job_name}{array_suffix}.out"
    err_rel    = f"{relative_log_dir}/{job_name}{array_suffix}.err"
    # JSONL stream of structured progress events. Producer:
    # :class:`euclid_polish.observability.Reporter`. Consumer: the
    # /api/fasrc/jobs/<jobid>/status endpoint.
    events_rel = f"{relative_log_dir}/{job_name}{array_suffix}.events"
    exit_rel = f"{relative_log_dir}/{job_name}{array_suffix}.exit"
    runtime_array_suffix = (
        "-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
        if array_count > 1 else ""
    )
    events_runtime_rel = (
        f"{relative_log_dir}/{job_name}{runtime_array_suffix}.events"
    )
    exit_runtime_rel = f"{relative_log_dir}/{job_name}{runtime_array_suffix}.exit"

    # 14 spaces of leading indent on continuation lines — must equal
    # or exceed the heredoc body's 8-space dedent baseline, otherwise
    # textwrap.dedent strips a smaller common prefix and the whole
    # script gets a residual indent that breaks bash syntax.
    cmd_line = " \\\n              ".join(shlex.quote(a) for a in cmd_argv)

    n_gpus = int(resources.n_gpus)
    # IMPORTANT — the trailing 8 spaces on gres_line are required.
    #
    # The template uses ``textwrap.dedent`` with an 8-space baseline;
    # ``gres_line`` is inlined on the same template line as the next
    # ``#SBATCH`` directive. If we wrote just ``"#SBATCH --gres=...\n"``
    # the newline would break out of the f-string's indentation: the
    # line *after* the gres directive would land at column 0, which
    # makes ``textwrap.dedent`` find a common prefix of "" and strip
    # nothing — the resulting script's ``#!/bin/bash`` keeps 8 leading
    # spaces and sbatch rejects it with "first line must start with #!".
    # Padding the newline with 8 spaces re-aligns the next line back
    # onto the template's indent so dedent finds a uniform common
    # prefix again.
    gres_line = (
        f"#SBATCH --gres=gpu:{n_gpus}\n        " if n_gpus > 0 else ""
    )
    array_line = (
        f"#SBATCH --array=0-{array_count - 1}%{array_parallel}\n        "
        if array_count > 1 else ""
    )
    # Sanitize anything embedded inside a double-quoted ``echo`` line —
    # newlines would split the echo, and single quotes are stripped to
    # match what users see in the rendered log banner. The caller's
    # ``banner_line`` already includes the label so we sanitize it
    # in one place.
    safe_banner = (banner_line.replace("\n", " ")
                              .replace('"', "")
                              .replace("'", "")[:240])
    step_id_echo = (
        f'\n        echo "STEP_ID={step_id}"' if step_id else ""
    )

    _conda_block = conda_activate_snippet(
        conda_env_path or cfg.conda_env_path,
        load_cuda=n_gpus > 0,
    )
    if n_gpus == 0:
        cuda_visibility = 'export CUDA_VISIBLE_DEVICES=""'
    elif gpus_used is not None and 0 < int(gpus_used) < n_gpus:
        cuda_visibility = ('export CUDA_VISIBLE_DEVICES="$(echo "${CUDA_VISIBLE_DEVICES:-}"'
                           f' | cut -d, -f1-{int(gpus_used)})"')
    else:
        cuda_visibility = ""
    body = textwrap.dedent(f"""\
        #!/bin/bash
        #SBATCH --job-name={shlex.quote(job_name)}
        #SBATCH --partition={shlex.quote(resources.partition)}
        {gres_line}{array_line}#SBATCH --cpus-per-task={int(resources.n_cpus)}
        #SBATCH --mem={resources.memory}
        #SBATCH --time={resources.time_limit}
        #SBATCH --output={out_rel}
        #SBATCH --error={err_rel}

        set -euo pipefail
        cd "$SLURM_SUBMIT_DIR"
        export PYTHONPATH="$(pwd):${{PYTHONPATH:-}}"
        mkdir -p {relative_log_dir}
        __FASRC_EXIT_PATH__={exit_runtime_rel}
        trap '__FASRC_RC__=$?; printf "%s\\n" "$__FASRC_RC__" > "$__FASRC_EXIT_PATH__"' EXIT

        echo "============================================================"
        echo "{safe_banner}"
        echo "Job id:   ${{SLURM_JOB_ID:-local}}"
        echo "Host:     $(hostname)"
        echo "Started:  $(date)"
        echo "Workdir:  $(pwd)"
        echo "Resources: cpus={int(resources.n_cpus)} gpus={n_gpus} "\\
             "mem={resources.memory} time={resources.time_limit} "\\
             "partition={resources.partition}"
        echo "============================================================"
        __FASRC_T0__=$(date +%s)

        export EUCLID_POLISH_DATA_DIR={shlex.quote(cfg.data_dir)}
        export EUCLID_POLISH_CKPT_DIR={shlex.quote(cfg.ckpt_dir)}
        export EUCLID_POLISH_TNG_STORE_DIR={shlex.quote(cfg.resolved_tng_store_dir())}
        # ``Reporter.from_env()`` reads this to open the per-job
        # structured events stream.
        export EUCLID_POLISH_EVENTS_PATH={events_runtime_rel}
        # The WebUI bar is driven by the Reporter, so silence every tqdm
        # progress bar in the job — otherwise they flood the .err log with
        # redundant ASCII frames. ``tqdm.write`` status lines (.out) stay.
        export TQDM_DISABLE=1
        mkdir -p "$EUCLID_POLISH_DATA_DIR" "$EUCLID_POLISH_CKPT_DIR"

        module purge
        {cuda_visibility}
        __CONDA_BLOCK__
        # ``module load`` puts the system (old) libstdc++ on LD_LIBRARY_PATH;
        # prepend the activated env's lib so its newer libstdc++ wins —
        # otherwise numpy/torch C-extensions fail with "GLIBCXX_3.4.xx not
        # found by /lib64/libstdc++.so.6".
        export LD_LIBRARY_PATH="${{CONDA_PREFIX}}/lib:${{LD_LIBRARY_PATH:-}}"

        echo "Python:  $(which python)"
        python -u {cmd_line}

        __FASRC_T1__=$(date +%s)
        __FASRC_RUNTIME__=$((__FASRC_T1__ - __FASRC_T0__))
        echo "============================================================"
        echo "Finished: $(date)"
        echo "RUNTIME_SECONDS=${{__FASRC_RUNTIME__}}"{step_id_echo}
        echo "============================================================"
    """).replace("__CONDA_BLOCK__", _conda_block)
    # Repo-relative entry script (e.g. "scripts/train_ensemble.py") — the
    # submitter checks it exists on FASRC BEFORE sbatching, so a repo that
    # hasn't been pulled fails with an actionable message instead of a
    # cryptic ENOENT after the job starts (and burns its queue slot).
    entry = (cmd_argv[0]
             if cmd_argv and not cmd_argv[0].startswith("/")
             and cmd_argv[0].endswith(".py") else None)
    return {
        "body":   body,
        "script": script_rel,
        "out":    out_rel,
        "err":    err_rel,
        "events": events_rel,
        "exit":   exit_rel,
        "name":   job_name,
        "entry":  entry,
        "array_count": array_count,
        "array_parallelism": array_parallel,
    }
