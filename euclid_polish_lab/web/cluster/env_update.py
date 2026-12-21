"""Updating the conda environment on the cluster from ``environment.yml``, as a local job."""

from __future__ import annotations

import contextlib
import shlex
from typing import Any

from euclid_polish_lab.web.fasrc_config import FasrcConfig
from euclid_polish_lab.web.jobs import REGISTRY as JOB_REGISTRY
from euclid_polish_lab.web.remote import SSHSession

#: Starts the line with the exit codes, which the plain output stream does not carry.
_EXIT_MARK = "__EP_EXIT__"
#: The line of the heartbeat. It is not shown in the job's log.
_ALIVE_MARK = "__EP_ALIVE__"
HEARTBEAT_S: float = 2.0


def _watchdog(period_s: float) -> str:
    """Start of the command: a heartbeat that ends the remote processes once nobody listens.

    Closing the stream (a cancel) ends only the local ``ssh``. There is no terminal, so the remote processes
    get no signal, and a ``mamba`` that prints nothing would run on. The loop prints every ``period_s``; into
    a closed channel the write fails, because SIGPIPE is ignored, and it runs ``kill -TERM 0``. ``sshd``
    starts every command in a session of its own, so group 0 is this command and nothing else. The ``EXIT``
    trap stops the loop after a normal end, and ``sleep`` writes to /dev/null so it does not hold the channel.

    A local stand-in for the session must start the command in its own session too, as
    ``tests/_local_ssh.py`` does, or the signal reaches the caller.
    """
    return (
        "( trap '' PIPE; "
        f"while sleep {period_s:g} >/dev/null 2>&1; do "
        f"echo {_ALIVE_MARK} 2>/dev/null || kill -TERM 0; "
        "done ) & __ep_hb=$!; "
        "trap 'kill $__ep_hb 2>/dev/null' EXIT; "
    )


def _command(cfg: FasrcConfig) -> str:
    """The update with its heartbeat and its exit codes.

    ``module`` is a shell function that a shell without a login does not have until ``lmod.sh`` is read.
    ``yes`` answers the question of mamba 2. It dies of SIGPIPE when mamba is done, so the pipeline always
    fails under ``pipefail``; the last of the printed codes is mamba's own, or that of the step before it.
    """
    return (
        _watchdog(HEARTBEAT_S)
        + "set -o pipefail; "
        "[ -f /etc/profile.d/lmod.sh ] && source /etc/profile.d/lmod.sh; "
        f"cd {shlex.quote(cfg.repo_path)} && "
        "module purge 2>/dev/null || true; "
        "module load python && "
        "echo '--- mamba: '$(which mamba) && "
        f"yes | mamba env update -p {shlex.quote(cfg.conda_env_path)} "
        "-f environment.yml 2>&1"
        f'; echo "{_EXIT_MARK}=${{PIPESTATUS[*]}}"')


def start(ssh: SSHSession, cfg: FasrcConfig) -> str:
    """Start the update and return the id of its job, whose log shows the remote output line by line.

    A cancel lands at the next heartbeat and stops the remote side about one heartbeat later. It can leave
    the environment half updated; another update completes it.
    """
    command = _command(cfg)

    def run(cap: Any) -> dict[str, int]:
        cap.write(f"$ remote: cd {cfg.repo_path}\n")
        cap.write("$ module load python\n")
        cap.write(f"$ yes | mamba env update -p {cfg.conda_env_path} -f environment.yml\n")
        exit_code: int | None = None
        lines = 0
        with contextlib.closing(ssh.stream(command)) as stream:
            for raw in stream:
                text = raw.replace("\r", "")
                # The mark can follow text without a line end, such as mamba's question; that text is kept.
                line = text.replace(_ALIVE_MARK, "")
                if line.startswith(f"{_EXIT_MARK}="):
                    with contextlib.suppress(ValueError, IndexError):
                        exit_code = int(line.split("=", 1)[1].split()[-1])
                    continue
                if line == text or line.strip():
                    cap.write(line + "\n")
                    lines += 1
                cap.tick(lines, 0, "mamba env update")
        if exit_code is None:
            raise RuntimeError("remote env update ended without reporting an exit code (connection dropped?)")
        if exit_code != 0:
            raise RuntimeError(f"remote env update failed with exit code {exit_code}")
        return {"exit_code": exit_code, "lines": lines}

    return JOB_REGISTRY.spawn("FASRC: update conda environment", run, kind="fasrc-env-update")
