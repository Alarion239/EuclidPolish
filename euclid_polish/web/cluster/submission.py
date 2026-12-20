"""Sending a rendered sbatch script to the cluster and recording the job."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
from collections.abc import Callable
from typing import Any, cast

from euclid_polish.observability import JobRecord
from euclid_polish.tracking import default_store
from euclid_polish.web import fasrc_config, fasrc_jobs

_HEREDOC_EOF = "__EUCLID_POLISH_EOF__"

_SBATCH_JOBID_RE = re.compile(r"Submitted batch job (\d+)")


def submit_sbatch_script(
    ssh: Any,
    *,
    cfg:      fasrc_config.FasrcConfig,
    built:    dict[str, Any],
    label:    str,
    params:   dict[str, Any],
    step_id:  str | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """Write a rendered sbatch script to FASRC, ``sbatch`` it, record it.

    Parameters
    ----------
    ssh :
        A connected SSH session (e.g. ``STATE.ssh``). Must expose
        ``run(cmd, timeout=…) -> (rc, stdout, stderr)``.
    built :
        Return value of ``FASRCPipelineStep.build_sbatch_body``
        (:func:`fasrc_pipeline.render_sbatch_body`'s dict + ``params`` /
        ``payload_files``); this reads ``body``, ``script``, ``out``,
        ``err``, ``events``, ``entry`` and ``payload_files``.
    step_id :
        If given, the row is tagged in :class:`JobDB` via ``set_step_id``
        so the per-step runtime history queries pick it up.

    Returns
    -------
    (slurm_id, payload) :
        ``slurm_id`` is ``None`` on failure; in that case ``payload`` is
        the ``jsonify``-able error dict the caller can return directly.
        On success ``payload`` has ``ok=True`` and the fields the JS
        client expects.
    """
    # Fail fast when the job's entry script isn't in the FASRC repo yet — a
    # freshly-added script needs a `git pull` there before the job can run
    # (the sbatch template runs it from the repo checkout). Without this the
    # job starts, dies on a cryptic python ENOENT, and burns its queue slot.
    # `stat` (not a cached shell lookup) also nudges NFS to revalidate.
    entry = built.get("entry")
    if entry:
        rc, _out, _err = ssh.run(
            f"stat {shlex.quote(cfg.repo_path + '/' + entry)} >/dev/null 2>&1",
            timeout=15)
        if rc != 0:
            return None, {"ok": False, "error": (
                f"{entry} is not in the FASRC repo at {cfg.repo_path} — "
                "the checkout there is behind. Run `git pull` in that "
                "directory (or push your branch first), wait a few seconds "
                "for NFS to catch up, then resubmit.")}

    remote_script = f"{cfg.repo_path}/{built['script']}"
    remote_script_dir = (
        f"{cfg.repo_path}/{os.path.dirname(built['script'])}"
    )
    payload_files = built.get("payload_files") or {}
    if not isinstance(payload_files, dict):
        return None, {"ok": False, "error": "job payload files are malformed"}
    remote_payloads: list[tuple[str, str]] = []
    repo_root = os.path.normpath(cfg.repo_path)
    for relative_path, content in payload_files.items():
        if not isinstance(relative_path, str) or not isinstance(content, str):
            return None, {
                "ok": False, "error": "job payload files are malformed",
            }
        remote_path = os.path.normpath(
            os.path.join(repo_root, relative_path)
        )
        try:
            inside_repo = os.path.commonpath((repo_root, remote_path)) == repo_root
        except ValueError:
            inside_repo = False
        if (
            not relative_path
            or os.path.isabs(relative_path)
            or not inside_repo
        ):
            return None, {
                "ok": False,
                "error": f"invalid job payload path: {relative_path!r}",
            }
        remote_payloads.append((remote_path, content))
    remote_dirs = {
        remote_script_dir,
        *(os.path.dirname(path) for path, _content in remote_payloads),
    }
    rc, _out, err = ssh.run(
        "mkdir -p " + " ".join(
            shlex.quote(path) for path in sorted(remote_dirs)
        ),
        timeout=20,
    )
    if rc != 0:
        return None, {"ok": False,
                      "error": f"failed to create script directory: {err.strip()}"}

    write_text = cast(
        Callable[..., tuple[int, str, str]] | None,
        getattr(ssh, "write_text", None),
    )
    if remote_payloads and not callable(write_text):
        return None, {"ok": False, "error": (
            "the SSH connection cannot stream large job payload files; "
            "reconnect with the current WebUI server and resubmit"
        )}
    for remote_payload, content in remote_payloads:
        assert callable(write_text)
        rc, _out, err = write_text(
            remote_payload, content, executable=False, timeout=60,
        )
        if rc != 0:
            return None, {"ok": False, "error": (
                "failed to write job payload "
                f"{os.path.basename(remote_payload)}: {err.strip()}"
            )}
    if callable(write_text):
        rc, _out, err = write_text(
            remote_script, built["body"], executable=True, timeout=20,
        )
    else:
        # Compatibility for lightweight test/dry-run SSH doubles. Production
        # SSHSession uses write_text() so large embedded fit artifacts travel
        # over stdin instead of overflowing the ControlMaster command packet.
        write_cmd = (
            f"cat > {shlex.quote(remote_script)} <<'{_HEREDOC_EOF}'\n"
            f"{built['body']}"
            f"{_HEREDOC_EOF}\n"
            f"chmod +x {shlex.quote(remote_script)}"
        )
        rc, _out, err = ssh.run(write_cmd, timeout=20)
    if rc != 0:
        return None, {"ok": False,
                      "error": f"failed to write script: {err.strip()}"}

    rc, out, err = ssh.run(
        f"cd {cfg.repo_path} && sbatch {built['script']}",
        timeout=20,
    )
    if rc != 0:
        return None, {"ok": False,
                      "error": f"sbatch failed: {err.strip()}"}
    m = _SBATCH_JOBID_RE.search(out)
    if not m:
        return None, {"ok": False,
                      "error": f"unparseable sbatch output: {out}"}
    slurm_id    = m.group(1)
    log_path    = f"{cfg.repo_path}/{built['out']}"
    err_path    = f"{cfg.repo_path}/{built['err']}"
    # ``built`` may be missing ``events`` for callers that built their
    # script through an older path; tolerate either shape.
    events_rel  = built.get("events")
    events_path = f"{cfg.repo_path}/{events_rel}" if events_rel else None
    fasrc_jobs.DB.insert(
        slurm_id,
        label=label,
        params=params,
        script_path=remote_script,
        log_path=log_path,
        err_path=err_path,
        events_path=events_path,
    )
    if step_id:
        fasrc_jobs.DB.set_step_id(slurm_id, step_id)

    # Mirror into the CSV submission log. Resource fields come straight
    # from ``params`` (the form values, post-validation by
    # :class:`StepResources.from_form_strict` → ``to_dict()``) so the log
    # matches what SLURM saw on the ``#SBATCH`` lines. Script-specific
    # params (n_stars, steps, …) are JSON-encoded into
    # the ``params_json`` column. Errors here must not break the
    # submit response, so swallow + log instead of raising.
    try:  # noqa: SIM105 — suppress() would awkwardly wrap a 25-line JobRecord(...)
        fasrc_jobs.JOBLOG.record_submission(JobRecord(
            jobid=slurm_id,
            step_id=step_id or "",
            label=label,
            partition=str(params.get("partition", "")),
            req_cpus=int(params.get("n_cpus") or 0),
            req_gpus=int(params.get("n_gpus") or 0),
            req_memory=str(params.get("memory", "")),
            req_time_limit=str(params.get("time_limit", "")),
            # ``sort_keys`` is load-bearing: the per-step history lookup
            # filters by exact ``params_json`` string equality, so two
            # submissions with the same task params must serialise
            # identically regardless of form-field insertion order.
            params_json=json.dumps(
                {k: v for k, v in params.items()
                 if k not in ("partition", "n_cpus", "n_gpus", "memory",
                              "time_limit", "confirm", "label", "preset")},
                ensure_ascii=False, separators=(",", ":"),
                sort_keys=True,
            ),
            script_path=remote_script,
            log_path=log_path,
            err_path=err_path,
            events_path=events_path or "",
        ))
    except Exception:
        # The CSV log is a side channel; never let it fail the submit.
        pass

    # Record the submission in the active tracking campaign's job log so the
    # "lab notebook" captures every job + its params (req: all FASRC jobs
    # logged with parameters). Best-effort: a missing campaign falls back to
    # tracking/unassigned_fasrc_jobs.jsonl, and any failure is swallowed so
    # tracking never breaks a submit.
    with contextlib.suppress(Exception):
        default_store().log_fasrc_job({
            "jobid":       slurm_id,
            "step_id":     step_id or "",
            "label":       label,
            "params":      params,
            "script_path": remote_script,
            "log_path":    log_path,
            "err_path":    err_path,
            "events_path": events_path or "",
        })

    payload: dict[str, Any] = {
        "ok":          True,
        "jobid":       slurm_id,
        "label":       label,
        "log_path":    log_path,
        "events_path": events_path,
        "params":      params,
    }
    if step_id:
        payload["step_id"] = step_id
    return slurm_id, payload
