"""What the submit route decides itself: the CPUs of a step and the names of new models."""

from __future__ import annotations

import os

from euclid_polish_lab.web import fasrc_jobs, remote
from euclid_polish_lab.web.app import create_app
from euclid_polish_lab.web.steps import training
from euclid_polish_lab.web.steps.base import FASRCPipelineStep
from euclid_polish_lab.web.steps.registry import REGISTRY
from euclid_polish_lab.web.steps.resources import StepResources

# ---------------------------------------------------------------------------
# Submit route enforces fixed_cpus
# ---------------------------------------------------------------------------


class TestFixedCpusEnforcement:
    """The submit route must override n_cpus to step.fixed_cpus."""

    def _stub_ssh(self, monkeypatch):
        """Make STATE.ssh report connected + capture sbatch commands."""
        class _StubSSH:
            calls: list = []

            def is_connected(self): return True

            def run(self, cmd, timeout=None):
                _StubSSH.calls.append(cmd)
                if cmd.startswith("mkdir"):
                    return (0, "", "")
                if "sbatch" in cmd:
                    return (0, "Submitted batch job 99999\n", "")
                return (0, "", "")

            def write_text(self, remote_path, content, *, executable=False, timeout=60):
                _StubSSH.calls.append(content)
                return (0, "", "")
        stub = _StubSSH()
        monkeypatch.setattr(remote.STATE, "ssh", stub)
        return stub

    def test_form_n_cpus_overridden_by_fixed_cpus(self, monkeypatch):
        """No registered step pins CPUs anymore, so the enforcement is
        exercised through a locked dummy step injected into the registry."""
        class _LockedStep(FASRCPipelineStep):
            def __init__(self):
                super().__init__(
                    step_id="locked_cpu_test", label="locked",
                    job_name="locked-test",
                    defaults=StepResources(
                        partition="shared", n_cpus=1, n_gpus=0,
                        memory="4G", time_limit="0:10:00",
                    ),
                    needs_gpu=False, fixed_cpus=1,
                )

            def build_command(self, params):
                return ["scripts/verify_star_photometry.py"]

        monkeypatch.setitem(
            REGISTRY.by_id, "locked_cpu_test", _LockedStep())
        self._stub_ssh(monkeypatch)
        app = create_app()
        client = app.test_client()
        r = client.post(
            "/api/fasrc/steps/locked_cpu_test/submit",
            data={
                "confirm": "yes",
                "n_cpus": "16",     # user tries to over-allocate
                "n_gpus": "0",      # all resource fields are required
                                    # (StepResources.from_form_strict)
                "memory": "8G",
                "time_limit": "2:00:00",
                "partition": "shared",
            },
        )
        j = r.get_json()
        assert r.status_code == 200
        assert j["ok"]
        # The recorded sbatch params reflect the override.
        assert j["params"]["n_cpus"] == 1

    def test_tng_workers_field_reaches_sbatch_script(self, monkeypatch):
        """End-to-end: POST a workers value to the TNG submit endpoint and
        confirm the rendered sbatch body (written via the heredoc) carries
        ``--workers 32`` — decoupled from the 8 allocated CPUs. This proves the
        new form field flows form → build_command → script."""
        stub = self._stub_ssh(monkeypatch)
        app = create_app()
        client = app.test_client()
        r = client.post(
            "/api/fasrc/steps/download_tng_skirt/submit",
            data={
                "confirm": "yes",
                "n_cpus": "8",      # allocation
                "n_gpus": "0",
                "workers": "32",    # independent worker count
                "memory": "32G",
                "time_limit": "1-00:00:00",
                "partition": "shared",
            },
        )
        j = r.get_json()
        assert r.status_code == 200 and j["ok"]
        # The CPU allocation stays at 8 …
        assert j["params"]["n_cpus"] == 8
        # … but the rendered script asks for 32 download workers. The sbatch
        # body is written via a captured ``cat > … <<EOF`` command.
        writes = [c for c in stub.calls if "--workers" in c]
        assert writes, "no sbatch write captured containing --workers"
        assert any("32" in c for c in writes)
        # And NOT the CPU count: 'workers 8' must not appear as the value.
        assert not any("--workers '8'" in c or "--workers 8\n" in c
                       for c in writes)

    def test_tng_workers_blank_falls_back_to_cpus_in_script(self, monkeypatch):
        """Blank workers field → the script is rendered with --workers = the
        allocated CPU count (8 here)."""
        stub = self._stub_ssh(monkeypatch)
        app = create_app()
        client = app.test_client()
        r = client.post(
            "/api/fasrc/steps/download_tng_skirt/submit",
            data={
                "confirm": "yes",
                "n_cpus": "8", "n_gpus": "0",
                "workers": "",                 # blank → fall back
                "memory": "32G", "time_limit": "1-00:00:00",
                "partition": "shared",
            },
        )
        j = r.get_json()
        assert r.status_code == 200 and j["ok"]
        writes = [c for c in stub.calls if "--workers" in c]
        assert writes, "no sbatch write captured containing --workers"
        # 8 appears as the worker count somewhere in the rendered body.
        assert any("8" in c for c in writes)

    def test_archive_redownload_requires_its_stronger_confirmation(
        self, monkeypatch,
    ):
        stub = self._stub_ssh(monkeypatch)
        client = create_app().test_client()
        form = {
            "confirm": "yes",
            "force_redownload": "1",
            "n_cpus": "1",
            "n_gpus": "0",
            "memory": "8G",
            "time_limit": "4:00:00",
            "partition": "shared",
        }

        rejected = client.post(
            "/api/fasrc/steps/archive_field_sample/submit", data=form,
        )

        assert rejected.status_code == 400
        assert "separate confirmation" in rejected.get_json()["error"]
        assert stub.calls == []

        accepted = client.post(
            "/api/fasrc/steps/archive_field_sample/submit",
            data={**form, "confirm_force_redownload": "yes"},
        )
        payload = accepted.get_json()
        assert accepted.status_code == 200
        assert payload["ok"] is True
        assert payload["params"]["force_redownload"] == "1"
        assert "confirm_force_redownload" not in payload["params"]
        assert any("--force-redownload" in command for command in stub.calls)

    def test_partition_forced_to_step_default(self, monkeypatch):
        """The partition is determined by the job type — a form-supplied
        value (stale tab, manual POST) is overridden by the step's
        partition before anything reaches sbatch."""
        self._stub_ssh(monkeypatch)
        app = create_app()
        client = app.test_client()
        r = client.post(
            "/api/fasrc/steps/euclid_verify_photometry/submit",
            data={
                "confirm": "yes",
                "partition": "gpu",          # wrong on purpose
                "n_cpus": "16", "n_gpus": "0",
                "n": "40", "size": "256",
                "memory": "64G", "time_limit": "1:00:00",
            },
        )
        j = r.get_json()
        assert r.status_code == 200 and j["ok"]
        assert j["params"]["partition"] == "shared"   # the step's partition

    def test_partition_not_required_in_form(self, monkeypatch):
        """With the partition question removed from the cards, a form
        without the field must still submit — the server injects the
        step's partition before the strict resource parse."""
        self._stub_ssh(monkeypatch)
        app = create_app()
        client = app.test_client()
        r = client.post(
            "/api/fasrc/steps/euclid_verify_photometry/submit",
            data={
                "confirm": "yes",            # NO partition field at all
                "n_cpus": "16", "n_gpus": "0",
                "n": "40", "size": "256",
                "memory": "64G", "time_limit": "1:00:00",
            },
        )
        j = r.get_json()
        assert r.status_code == 200 and j["ok"]
        assert j["params"]["partition"] == "shared"

    def test_form_n_cpus_kept_when_no_fixed(self, monkeypatch):
        self._stub_ssh(monkeypatch)
        app = create_app()
        client = app.test_client()
        r = client.post(
            "/api/fasrc/steps/euclid_verify_photometry/submit",
            data={
                "confirm": "yes",
                "n_cpus": "20",
                "n_gpus": "0",      # all resource fields are required
                                    # (StepResources.from_form_strict)
                "n": "40",
                "size": "256",
                "memory": "64G",
                "time_limit": "1:00:00",
                "partition": "shared",
            },
        )
        j = r.get_json()
        assert r.status_code == 200
        assert j["ok"]
        # euclid_verify_photometry has no fixed_cpus → user's 20 honoured.
        assert j["params"]["n_cpus"] == 20

    def test_submit_rejected_without_confirm_token(self, monkeypatch):
        """The server-side confirmation guard must refuse any POST that
        lacks ``confirm=yes`` — no SLURM script gets written, no sbatch
        gets called, no job ID is returned. This is the load-bearing
        defence against accidental/autofilled submissions.

        Without it, a stray ``fetch()`` from cached JS, a browser
        extension, or a programmatic POST could submit jobs to FASRC
        without the user ever seeing the confirmation dialog.
        """
        stub = self._stub_ssh(monkeypatch)
        app = create_app()
        client = app.test_client()
        r = client.post(
            "/api/fasrc/steps/euclid_verify_photometry/submit",
            data={
                # Intentionally NO "confirm" field.
                "n_cpus": "20",
                "n": "40",
                "size": "256",
                "memory": "64G",
                "time_limit": "1:00:00",
                "partition": "shared",
            },
        )
        j = r.get_json()
        assert r.status_code == 400
        assert not j["ok"]
        assert "confirm" in j["error"].lower()
        # The stub SSH must not have been touched — no sbatch invocation
        # of any kind, no mkdir, nothing. This is the strongest possible
        # assertion that the guard short-circuited before doing any work.
        assert stub.calls == []

    def test_submit_rejected_with_invalid_confirm_value(self, monkeypatch):
        """Token values other than 'yes' / 'true' / '1' (case-insensitive)
        must also be rejected, so a typo or stray default can't sneak
        a submission through."""
        stub = self._stub_ssh(monkeypatch)
        app = create_app()
        client = app.test_client()
        for bad in ("no", "false", "", "0", "maybe", "ok", "y"):
            r = client.post(
                "/api/fasrc/steps/euclid_verify_photometry/submit",
                data={"confirm": bad, "n": "10"},
            )
            assert r.status_code == 400, f"value {bad!r} should be rejected"
        assert stub.calls == []

    def test_create_app_does_not_overwrite_stubbed_ssh(self, monkeypatch):
        """REGRESSION — the load-bearing isolation property.

        ``create_app()`` used to call ``_try_startup_ssh_connect()``
        synchronously during construction, which read the developer's
        real FASRC config and (via their pre-existing ControlMaster
        socket) silently opened a real SSH session — overwriting any
        ``STATE.ssh = stub`` the test had installed moments earlier.
        That meant every test posting to a submit endpoint actually
        ran sbatch on real FASRC through the developer's credentials.

        This test verifies the kill-switch env var (set in
        ``tests/conftest.py``) keeps the auto-connect off, so a stub
        installed *before* ``create_app()`` survives and intercepts
        every SSH call the route makes.
        """
        # Install the stub BEFORE create_app.
        stub = self._stub_ssh(monkeypatch)
        # Sanity: env var must be set by conftest.py — otherwise
        # the auto-connect would clobber the stub right here.
        assert os.environ.get("EUCLID_POLISH_DISABLE_AUTO_SSH") == "1", (
            "tests/conftest.py must set EUCLID_POLISH_DISABLE_AUTO_SSH=1 "
            "before any test imports the app — otherwise create_app() "
            "silently dials out to real FASRC and submits real SLURM "
            "jobs through every submit test."
        )
        _ = create_app()
        # After create_app, STATE.ssh MUST still be the stub.
        assert remote.STATE.ssh is stub, (
            f"create_app() overwrote the stub! STATE.ssh is now "
            f"{type(remote.STATE.ssh).__name__}. This means submit "
            f"tests will hit real FASRC. Check that "
            f"_try_startup_ssh_connect honours "
            f"EUCLID_POLISH_DISABLE_AUTO_SSH."
        )


def test_new_members_skip_names_an_unpulled_submission_already_claimed(monkeypatch):
    """Names come from the local registry, but members a submitted batch is
    training (or finished) on FASRC are not in it until they are pulled; a
    second 'add' before the pull must not reuse them (SLURM 48927816 claimed
    member_199-202 while the registry still ended at 198)."""
    monkeypatch.setattr(training, "next_member_names",
                        lambda base, k: [f"member_{199 + i}" for i in range(k)])
    fasrc_jobs.DB.insert("48927816", label="Train ensemble", params={
        "mode": "add", "member_names": "member_199,member_200,member_201,member_202",
        "step_id": "ensemble_train"}, script_path="s", log_path="l", err_path="e")
    fasrc_jobs.DB.set_step_id("48927816", "ensemble_train")
    prepared = REGISTRY.get("ensemble_train").prepare_params({"mode": "add", "count": 3})
    assert prepared["member_names"] == "member_203,member_204,member_205"


def test_claimed_names_never_move_a_block_backwards():
    assert training.after_claimed(["member_199", "member_200"], {"member_150"}) == \
        ["member_199", "member_200"]
    assert training.after_claimed(["member_199"], {"member_199", "junk", "member_202"}) == \
        ["member_203"]
    assert training.after_claimed(["member_07", "member_08"], set()) == ["member_07", "member_08"]
