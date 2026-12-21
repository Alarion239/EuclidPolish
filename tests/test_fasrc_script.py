"""Unit tests for the sbatch script template.

These don't touch SSH at all — :func:`render_sbatch_body` and the
:class:`RunPipelineStep` builder are pure-Python and return a dict. The
surviving ``run_pipeline.py`` step is ``synthetic_generate``, so the
shared argv / sbatch-rendering behaviour is exercised through it. We
check:

  * every numeric field reaches its ``#SBATCH`` line verbatim,
  * paths get shell-quoted so spaces/specials can't inject,
  * the conda env path and data/ckpt env vars route through the user's
    settings, not the developer's defaults,
  * extra ``run_pipeline.py`` flags are appended literally,
  * CPU-only steps drop the ``--gres`` line; GPU steps keep it,
  * the file paths returned for log/err line up with the ``--output``
    and ``--error`` lines inside the script body.
"""

from __future__ import annotations

import pytest

from euclid_polish_lab.web.fasrc_config import FasrcConfig
from euclid_polish_lab.web.steps.registry import REGISTRY
from euclid_polish_lab.web.steps.resources import StepResources


@pytest.fixture(autouse=True)
def _active_population_calibrations(monkeypatch):
    """Keep script-rendering tests hermetic from the on-disk artifacts.

    ``prepare_params`` fails closed when the activated joint-galaxy artifact
    is stale (e.g. a pre-v15 fit) or no stellar calibration is active — as on
    a clean checkout (CI), where the gitignored data dir holds neither. These
    tests exercise sbatch rendering, not calibration validity.
    """
    joint = {
        "fingerprint": "j" * 64,
        "generation": {"surface_density_arcmin2": 123.0},
    }
    stars = {
        "fingerprint": "s" * 64,
        "population": {"density_arcmin2": 3.0},
    }
    monkeypatch.setattr(
        "euclid_polish_lab.web.helpers.population_calibration.joint_galaxy_state",
        lambda: {"active": joint, "is_active": True},
    )
    monkeypatch.setattr(
        "euclid_polish_lab.web.helpers.population_calibration.star_state",
        lambda: {"active": stars, "is_active": True},
    )


def _params(**overrides):
    p = {
        "n_train": 6400, "n_valid": 200, "image_size": 510,
        "extra_flags": "",
    }
    p.update(overrides)
    return p


def _resources(**overrides):
    r = {"partition": "gpu", "n_gpus": 1, "n_cpus": 8, "memory": "32G",
             "time_limit": "12:00:00"}
    r.update(overrides)
    return StepResources(**r)


def _build(label="test run", *, cfg=None, params=None, resources=None,
           step_id="synthetic_generate"):
    """Render a script the way the Flask handler would."""
    return REGISTRY.get(step_id).build_sbatch_body(
        params=params or _params(),
        resources=resources or _resources(),
        cfg=cfg or FasrcConfig(),
        label=label,
    )


def test_basic_script_contains_all_sbatch_fields():
    built = _build()
    body = built["body"]
    assert body.startswith("#!/bin/bash")
    assert "#SBATCH --job-name=" in body
    # shlex.quote() leaves bare identifiers unquoted — match either form.
    assert ("#SBATCH --partition=gpu" in body
            or "#SBATCH --partition='gpu'" in body)
    assert "#SBATCH --gres=gpu:1" in body
    assert "#SBATCH --cpus-per-task=8" in body
    assert "#SBATCH --mem=32G" in body
    assert "#SBATCH --time=12:00:00" in body
    # log paths match the returned hints
    assert f"#SBATCH --output={built['out']}" in body
    assert f"#SBATCH --error={built['err']}" in body
    # python command uses the form's GENERATION params. Each argv token is
    # rendered on its own continuation line, so we check the tokens
    # individually rather than as a joined ``--name value`` substring.
    for token in ("--ntrain", "6400", "--nvalid", "200",
                  "--image-size", "510"):
        assert token in body, f"missing argv token: {token!r}"
    # Generation is standalone (decoupled from training): --skip-train is set
    # and the training-only knobs are gone entirely.
    assert "--skip-train" in body
    assert "--batch-size" not in body
    assert "--steps" not in body


def test_custom_resources_are_propagated():
    built = _build(
        label="big run",
        resources=_resources(n_gpus=2, n_cpus=24, memory="128G",
                             time_limit="2-00:00:00"),
    )
    body = built["body"]
    assert "#SBATCH --gres=gpu:2" in body
    assert "#SBATCH --cpus-per-task=24" in body
    assert "#SBATCH --mem=128G" in body
    assert "#SBATCH --time=2-00:00:00" in body


def test_paths_route_through_user_config():
    cfg = FasrcConfig(
        data_dir="/n/somewhere/data",
        ckpt_dir="/n/somewhere/ckpt",
        conda_env_path="/n/lab/conda-env",
    )
    body = _build(cfg=cfg)["body"]
    # shlex.quote leaves simple paths unquoted; either form is acceptable.
    assert ("export EUCLID_POLISH_DATA_DIR=/n/somewhere/data" in body
            or "export EUCLID_POLISH_DATA_DIR='/n/somewhere/data'" in body)
    assert ("export EUCLID_POLISH_CKPT_DIR=/n/somewhere/ckpt" in body
            or "export EUCLID_POLISH_CKPT_DIR='/n/somewhere/ckpt'" in body)
    # The TNG atlas store defaults to the compressed copy in lab storage.
    store = f"{cfg.repo_path}/data/tng_skirt_store"
    assert (f"export EUCLID_POLISH_TNG_STORE_DIR={store}" in body
            or f"export EUCLID_POLISH_TNG_STORE_DIR='{store}'" in body)
    custom = _build(cfg=FasrcConfig(tng_store_dir="/n/lab/atlas"))["body"]
    assert "export EUCLID_POLISH_TNG_STORE_DIR=/n/lab/atlas" in custom
    assert ("mamba activate /n/lab/conda-env" in body
            or "mamba activate '/n/lab/conda-env'" in body)
    assert 'export PYTHONPATH="$(pwd):${PYTHONPATH:-}"' in body


def test_extra_flags_appended_verbatim():
    body = _build(
        params=_params(extra_flags="--skip-generate --skip-convolve"),
    )["body"]
    # The argv tokens are shell-quoted individually and joined with
    # ``\``-continuations across multiple lines; both --skip-* flags
    # appear as standalone tokens.
    assert "--skip-generate" in body
    assert "--skip-convolve" in body


def test_log_paths_consistent_between_metadata_and_script():
    built = _build()
    # Each path in the returned dict shows up in the body verbatim once
    # in the SBATCH header.
    assert f"#SBATCH --output={built['out']}" in built["body"]
    assert f"#SBATCH --error={built['err']}"  in built["body"]
    # And the script's relpath matches what we'll write to FASRC. A
    # RunPipelineStep (synthetic_generate) writes to ``logs/jobs``.
    assert built["script"].endswith(".sh")
    assert built["script"].startswith("logs/jobs/")


def test_label_with_special_chars_does_not_break_shell():
    # Quotes in the label would otherwise break ``echo`` inside the script.
    body = _build(label="he said 'hi'; rm -rf /")["body"]
    # Single-quotes get stripped; the echo line still echoes a clean string.
    assert "Web-submitted job: he said hi; rm -rf /" in body
    echo_line = [l for l in body.splitlines()
                 if l.startswith('echo "Web-submitted')]
    assert echo_line, "echo banner line missing"


def test_bad_numeric_resource_fields_raise():
    """``StepResources.from_form`` is the validation boundary; non-numeric
    strings raise ``ValueError`` before the script renders. (Empty
    strings deliberately fall back to the step's default — the form
    sends blank fields for "use default", not for "reject submit".)"""
    with pytest.raises(ValueError):
        StepResources.from_form({"n_gpus": "abc"}, StepResources())


# ---------------------------------------------------------------------------
# RunPipelineStep behaviour (via the surviving synthetic_generate step)
# ---------------------------------------------------------------------------

def test_cpu_only_step_omits_gres():
    """Some SLURM configs reject ``--gres=gpu:0``; a CPU-only step must
    drop the --gres line entirely. ``synthetic_generate`` runs on CPU."""
    built = _build(
        step_id="synthetic_generate",
        resources=_resources(n_gpus=0, partition="shared"),
    )
    body = built["body"]
    assert "--gres" not in body, body
    assert "module load cuda" not in body
    assert 'export CUDA_VISIBLE_DEVICES=""' in body
    assert "--cpus-per-task=" in body
    # synthetic_generate always appends --skip-train via the step's argv.
    assert "--skip-train" in body


def test_gpu_step_keeps_gres_line():
    """The ensemble trainer is a GPU step and keeps its --gres line."""
    built = REGISTRY.get("ensemble_train").build_sbatch_body(
        params={"n_members": 2}, resources=_resources(n_gpus=1, partition="gpu"),
        cfg=FasrcConfig(), label="x",
    )
    body = built["body"]
    assert "#SBATCH --gres=gpu:1" in body
    assert "module load cuda" in body
    assert 'export CUDA_VISIBLE_DEVICES=""' not in body


def test_run_pipeline_step_banner_says_web_submitted():
    """RunPipelineStep jobs share the ``Web-submitted job:`` banner so
    existing log greps keep working."""
    body = _build(step_id="synthetic_generate")["body"]
    assert "Web-submitted job:" in body


def test_pipeline_step_banner_names_the_step():
    """Pipeline steps share the ``Pipeline step:`` banner."""
    body = REGISTRY.get("euclid_verify_photometry").build_sbatch_body(
        params={}, resources=StepResources(), cfg=FasrcConfig(),
        label="verify photometry",
    )["body"]
    assert "Pipeline step: euclid_verify_photometry" in body


def test_step_id_marker_is_emitted_for_history_tracking():
    """Every job emits ``STEP_ID=<step_id>`` at the tail so the runtime
    parser can attribute the wall time to the right step."""
    body = _build(step_id="synthetic_generate")["body"]
    assert "STEP_ID=synthetic_generate" in body
    assert "RUNTIME_SECONDS=" in body
