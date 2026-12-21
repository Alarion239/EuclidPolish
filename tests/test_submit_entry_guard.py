"""Submit-time guard: a job whose entry script is missing from the FASRC
repo checkout fails at submit with an actionable message (instead of
starting on SLURM and dying on a cryptic python ENOENT)."""

from __future__ import annotations

from euclid_polish_lab.web import fasrc_config
from euclid_polish_lab.web.cluster.submission import submit_sbatch_script
from euclid_polish_lab.web.steps.registry import REGISTRY
from euclid_polish_lab.web.steps.resources import StepResources


class _FakeSSH:
    """Records commands; ``stat`` returns ``stat_rc``, ``mkdir -p`` succeeds,
    and any other command fails the test."""

    def __init__(self, stat_rc: int):
        self.stat_rc = stat_rc
        self.commands: list[str] = []
        self.written: list[str] = []

    def run(self, cmd: str, timeout: int = 0):
        self.commands.append(cmd)
        if cmd.startswith("stat "):
            return self.stat_rc, "", ""
        if cmd.startswith("mkdir -p "):
            return 0, "", ""
        raise AssertionError(f"unexpected command past the guard: {cmd!r}")

    def write_text(self, remote_path: str, content: str, *, executable: bool = False, timeout: int = 60):
        """Files are written; the script itself finds the disk full."""
        self.written.append(remote_path)
        return (1, "", "disk full\n") if executable else (0, "", "")


def _built(step_id="psf_rotation_pool", params=None):
    step = REGISTRY.get(step_id)
    return step.build_sbatch_body(
        params=params or {}, resources=step.defaults,
        cfg=fasrc_config.load(), label="test")


def test_render_emits_repo_relative_entry():
    built = _built()
    assert built["entry"] == "scripts/pregenerate_psf_rotations.py"


def test_missing_entry_fails_before_sbatch():
    ssh = _FakeSSH(stat_rc=1)
    slurm_id, payload = submit_sbatch_script(
        ssh, cfg=fasrc_config.load(), built=_built(), label="test",
        params={})
    assert slurm_id is None
    assert not payload["ok"]
    assert "git pull" in payload["error"]
    assert "pregenerate_psf_rotations.py" in payload["error"]
    # exactly one remote command ran (the stat) — no script write, no sbatch
    assert len(ssh.commands) == 1 and ssh.commands[0].startswith("stat ")


def test_files_that_go_with_the_script_are_streamed_before_it_and_never_put_in_a_command():
    ssh = _FakeSSH(stat_rc=0)
    built = _built()
    built["payload_files"] = {"logs/jobs/frozen-population.json": "x" * 150_000}

    slurm_id, payload = submit_sbatch_script(
        ssh, cfg=fasrc_config.load(), built=built, label="test", params={})

    assert slurm_id is None
    assert payload == {"ok": False, "error": "failed to write script: disk full"}
    assert [path.rpartition("/")[2] for path in ssh.written] == [
        "frozen-population.json", built["script"].rpartition("/")[2]]
    assert max(map(len, ssh.commands)) < 1000
    assert not any("sbatch" in command for command in ssh.commands)
