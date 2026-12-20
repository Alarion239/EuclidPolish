"""Commands that run a script of the repository on the login node, without a job."""

from __future__ import annotations

import shlex

from euclid_polish.web import fasrc_config


def conda_activate_snippet(env_path: str, load_cuda: bool = False) -> str:
    """Return a zero-indented bash block that loads modules and activates a conda env.

    Generates ``module load python`` (plus ``module load cuda`` when
    ``load_cuda=True``) followed by a ``CONDA_SHLVL``-gated conda/mamba
    initialization and ``mamba activate``. Used by the sbatch scripts
    (:func:`fasrc_pipeline.render_sbatch_body`) and the login-node PSF
    cluster-metadata dump (``routes/psfs.py``) to eliminate duplicate
    inline shell snippets (``run_remote_python`` keeps its own,
    unconditional activation — see :func:`build_remote_python_command`).
    """
    env = shlex.quote(env_path)
    cuda_line = "\nmodule load cuda" if load_cuda else ""
    lines = [
        f"module load python{cuda_line}",
        "",
        'if [ -z "${CONDA_SHLVL:-}" ]; then',
        '  CONDA_BASE="$(conda info --base 2>/dev/null || true)"',
        '  if [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then',
        '    source "$CONDA_BASE/etc/profile.d/conda.sh"',
        '  fi',
        '  if [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/mamba.sh" ]; then',
        '    source "$CONDA_BASE/etc/profile.d/mamba.sh"',
        '  fi',
        'fi',
        f"mamba activate {env}",
    ]
    return "\n".join(lines)


def build_remote_python_command(
    cfg: fasrc_config.FasrcConfig, argv: list[str],
) -> str:
    """Build the ``bash -lc '…'`` string that runs a project script on the
    FASRC **login node** (no SLURM).

    Activates the conda/mamba env like the sbatch template's setup block
    (so it matches what already works on the cluster), except that
    ``conda.sh``/``mamba.sh`` are sourced unconditionally and ``conda
    activate`` is the fallback when ``mamba`` is missing (inline comment
    below), exports
    ``EUCLID_POLISH_DATA_DIR`` / ``EUCLID_POLISH_CKPT_DIR`` so the script
    reads/writes the shared netscratch paths, ``cd``s into the remote repo,
    and runs ``python -u <argv>``. ``argv`` is repo-relative (e.g.
    ``["scripts/query_brightest_stars.py", "--num-stars", "200"]``).

    A login shell (``bash -l``) is used so the user's conda init runs; the
    explicit source-conda block also covers non-init shells and an init
    that defined ``conda`` but not ``mamba``. The
    whole inner command is single-quoted via :func:`shlex.quote`, so the
    embedded ``$(…)`` / ``$CONDA_BASE`` are evaluated remotely, not locally.
    """
    env = shlex.quote(cfg.conda_env_path)
    py_cmd = "python -u " + " ".join(shlex.quote(a) for a in argv)
    inner = (
        # ``cd`` is the one strict step — bail loudly (127) if the repo
        # path is wrong rather than running python in the wrong place.
        f"cd {shlex.quote(cfg.repo_path)} || exit 127; "
        f"export PYTHONPATH={shlex.quote(cfg.repo_path)}:${{PYTHONPATH:-}}; "
        f"export EUCLID_POLISH_DATA_DIR={shlex.quote(cfg.data_dir)}; "
        f"export EUCLID_POLISH_CKPT_DIR={shlex.quote(cfg.ckpt_dir)}; "
        # Match the sbatch template: load python, then source conda+mamba
        # *unconditionally* (NOT gated on CONDA_SHLVL). A login shell often
        # has conda's base already active — which defines ``conda`` but not
        # ``mamba`` — so gating on CONDA_SHLVL left ``mamba`` undefined and
        # ``mamba activate`` exited 127. Sourcing every time fixes that.
        "module load python >/dev/null 2>&1 || true; "
        'CB="$(conda info --base 2>/dev/null || true)"; '
        'if [ -n "$CB" ] && [ -f "$CB/etc/profile.d/conda.sh" ]; then . "$CB/etc/profile.d/conda.sh"; fi; '
        'if [ -n "$CB" ] && [ -f "$CB/etc/profile.d/mamba.sh" ]; then . "$CB/etc/profile.d/mamba.sh"; fi; '
        # Prefer mamba (matches sbatch) but fall back to conda if the
        # install doesn't ship the mamba shell function.
        f"if command -v mamba >/dev/null 2>&1; then mamba activate {env}; else conda activate {env}; fi && "
        f"{py_cmd}"
    )
    return "bash -lc " + shlex.quote(inner)


def run_remote_python(
    ssh, *, cfg: fasrc_config.FasrcConfig, argv: list[str], timeout: int = 300,
) -> tuple[int, str, str]:
    """Run a project Python script on the FASRC login node over SSH.

    Synchronous (blocks up to ``timeout`` s) — meant for quick work like a
    catalog archive query, not heavy compute (that goes through
    :func:`submit_sbatch_script`). Returns ``(rc, stdout, stderr)``.
    """
    cmd = build_remote_python_command(cfg, argv)
    return ssh.run(cmd, timeout=timeout)
