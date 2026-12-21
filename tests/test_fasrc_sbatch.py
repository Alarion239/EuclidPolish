"""The job script that a pipeline step renders."""

from __future__ import annotations

import json
import shlex
from dataclasses import replace

import pytest

from euclid_polish.sky.generation.priors.euclid_galaxy_prior import (
    JOINT_EUCLID_GALAXY_VERSION,
)
from euclid_polish_lab.web import fasrc_config
from euclid_polish_lab.web.steps.base import FASRCPipelineStep
from euclid_polish_lab.web.steps.registry import REGISTRY
from euclid_polish_lab.web.steps.resources import StepResources
from tests._stand_ins import active_populations


@pytest.fixture
def cfg():
    return fasrc_config.FasrcConfig(
        ssh_user="alice",
        repo_path="/n/foo/EuclidPolish",
        data_dir="/n/foo/data",
        ckpt_dir="/n/foo/ckpt",
        conda_env_path="/n/foo/conda",
    )


class TestSbatchRendering:

    def test_synthetic_generation_stages_large_population_payloads(
        self, cfg, monkeypatch,
    ):
        joint = {
            "version": JOINT_EUCLID_GALAXY_VERSION,
            "fingerprint": "j" * 64,
            "generation": {"surface_density_arcmin2": 151.5},
            "large_histogram": "x" * 150_000,
        }
        stars = {
            "version": 6,
            "fingerprint": "s" * 64,
            "population": {"density_arcmin2": 3.0},
            "large_locus": "y" * 140_000,
        }
        monkeypatch.setattr(
            "euclid_polish_lab.web.helpers.population_calibration.joint_galaxy_state",
            lambda: {"active": joint, "candidate": joint, "is_active": True},
        )
        monkeypatch.setattr(
            "euclid_polish_lab.web.helpers.population_calibration.star_state",
            lambda: {"active": stars, "is_active": True},
        )

        step = REGISTRY.get("synthetic_generate")
        built = step.build_sbatch_body(
            params={"n_train": 10, "n_valid": 2, "n_test": 1},
            resources=step.defaults,
            cfg=cfg,
            label="large payload regression",
        )

        assert "--joint-galaxy-population-file" in built["body"]
        assert "--star-prior-file" in built["body"]
        assert "--vis-noise-calibration" not in built["body"]
        assert "--joint-galaxy-population-json" not in built["body"]
        assert "--star-prior-json" not in built["body"]
        assert "x" * 1_000 not in built["body"]
        assert "y" * 1_000 not in built["body"]
        assert len(built["body"].encode("utf-8")) < 20_000

        galaxy_path = built["params"]["_joint_galaxy_population_file"]
        star_path = built["params"]["_star_prior_file"]
        assert galaxy_path in built["payload_files"]
        assert star_path in built["payload_files"]
        assert json.loads(built["payload_files"][galaxy_path]) == joint
        assert json.loads(built["payload_files"][star_path]) == stars
        assert built["params"]["_joint_galaxy_population_fingerprint"] == "j" * 64
        assert built["params"]["_star_prior_fingerprint"] == "s" * 64
        assert len(built["params"]["_joint_galaxy_population_sha256"]) == 64
        assert len(built["params"]["_star_prior_sha256"]) == 64
        assert "_joint_galaxy_population_json" not in built["params"]
        assert "_star_prior_json" not in built["params"]
        assert not any(key.startswith("_vis_noise") for key in built["params"])

    def test_paths_use_job_name_and_timestamp(self, cfg):
        step = REGISTRY.get("vis_noise_sample")
        out = step.build_sbatch_body(
            params={"n_clusters": 5},
            resources=step.defaults, cfg=cfg, label="x",
        )
        assert out["name"].startswith("vis-noise-samples-")
        assert out["script"].startswith("logs/pipeline/")
        assert out["script"].endswith(".sh")
        assert out["out"].endswith(".out")
        assert out["err"].endswith(".err")

    def test_job_names_are_simple_and_stable(self, cfg, monkeypatch):
        """Every step's SLURM job name is its explicit ``job_name`` —
        simple, informative, and decoupled from step ids / pipeline
        prefixes, so squeue/sacct read sensibly and the names survive
        feature reshuffles."""
        expected = {
            "ensemble_train":               "ensemble-train",
            "synthetic_generate":           "synthetic-data",
            "euclid_query":                 "star-catalog",
            "euclid_verify_photometry":     "verify-photometry",
            "download_euclid_cutouts":      "star-cutouts",
            "extract_euclid_psf":           "euclid-psf",
            "download_tng_skirt":           "tng-atlas",
            "measure_tng_radii":             "tng-radii",
            "tng_grid":                     "tng-grid",
            "tng_stack":                    "tng-stack",
            "poster_cutout":                "poster-cutout",
            "vis_noise_sample":             "vis-noise-samples",
            "archive_field_sample":         "archive-fields",
            "psf_rotation_pool":            "psf-rotpool",
        }
        active_populations(monkeypatch)
        for step in REGISTRY.all():
            assert step.job_name == expected[step.step_id], (
                f"{step.step_id}: job_name {step.job_name!r}"
            )
            out = step.build_sbatch_body(
                params={},
                resources=step.defaults,
                cfg=cfg,
                label="x",
            )
            # name = <job_name>-<timestamp>; no legacy per-lane prefix
            # bolted onto the step id.
            assert out["name"].startswith(f"{step.job_name}-")
            assert f"--job-name={step.job_name}-" in out["body"]

    def test_gpu_step_emits_gres_line(self, cfg):
        step = REGISTRY.get("ensemble_train")
        out = step.build_sbatch_body(
            params={"steps": 1000, "count": 2},
            resources=step.defaults, cfg=cfg, label="x",
        )
        assert "--gres=gpu:1" in out["body"]
        assert "--partition=gpu" in out["body"]
        assert "#SBATCH --array=0-1%2" in out["body"]
        assert "%A_%a.out" in out["out"]
        assert "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.events" in out["body"]
        assert "--array-task" in out["body"]
        assert out["params"]["array_count"] == 2
        assert "--eval-images" not in out["body"]

    def test_ensemble_array_parallelism_is_capped(self, cfg):
        step = REGISTRY.get("ensemble_train")
        out = step.build_sbatch_body(
            params={"steps": 1000, "count": 3,
                    "array_max_parallel": 99},
            resources=step.defaults, cfg=cfg, label="x",
        )
        assert "#SBATCH --array=0-2%3" in out["body"]
        assert out["params"]["array_max_parallel"] == 3

    def test_gpu_step_first_line_is_valid_shebang(self, cfg):
        """REGRESSION: a previous version of build_sbatch_body inlined
        the gres directive with an embedded ``\\n`` inside the
        textwrap.dedent template. For n_gpus > 0 this broke the indent
        accounting and left the script with 12 leading spaces before
        ``#!/bin/bash``, which sbatch correctly rejected with "first
        line must start with #!".

        Any GPU configuration must produce a body that LITERALLY
        starts with ``#!/bin/bash\\n``. No leading whitespace, no
        empty line, no BOM."""
        for step_id in ("ensemble_train",):
            step = REGISTRY.get(step_id)
            # Force n_gpus to a non-zero value even if the default is 0,
            # so the test exercises the gres branch regardless of step
            # defaults shifting in future.
            resources = step.defaults
            resources_gpu = replace(resources, n_gpus=1, partition="gpu")
            out = step.build_sbatch_body(
                params={}, resources=resources_gpu, cfg=cfg,
                label=f"gpu shebang test {step_id}",
            )
            body = out["body"]
            assert body.startswith("#!/bin/bash\n"), (
                f"step {step_id!r} GPU body does not start with a "
                f"valid shebang. First 40 bytes (repr): "
                f"{body[:40]!r}"
            )
            assert "--gres=gpu:1" in body
            # And no SBATCH line should accidentally end up on the
            # same line as the gres directive due to a missing newline.
            assert "#SBATCH --gres=gpu:1\n" in body or \
                   "#SBATCH --gres=gpu:1\n#SBATCH" in body

    def test_cpu_step_omits_gres_line(self, cfg):
        # gpu:0 is silently rejected by some SLURM configs.
        step = REGISTRY.get("euclid_verify_photometry")
        out = step.build_sbatch_body(
            params={"n": 40},
            resources=step.defaults, cfg=cfg, label="x",
        )
        assert "--gres=" not in out["body"]

    def test_all_steps_first_line_is_valid_shebang(self, cfg, monkeypatch):
        """Every registered step must produce a body that begins with
        ``#!/bin/bash``. Sanity guard against future edits to the
        template that would break the dedent invariant."""
        active_populations(monkeypatch)
        for step in REGISTRY.all():
            for n_gpus in (0, 1, 2):
                resources = replace(step.defaults, n_gpus=n_gpus)
                out = step.build_sbatch_body(
                    params={},
                    resources=resources, cfg=cfg,
                    label=f"shebang test {step.step_id} n_gpus={n_gpus}",
                )
                body = out["body"]
                first_line = body.split("\n", 1)[0]
                assert first_line == "#!/bin/bash", (
                    f"step {step.step_id!r} (n_gpus={n_gpus}) first "
                    f"line is {first_line!r}, not '#!/bin/bash'"
                )

    def test_fixed_cpus_renders_in_header(self, cfg):
        """A step's resource CPU count must land on --cpus-per-task."""
        step = REGISTRY.get("euclid_verify_photometry")
        out = step.build_sbatch_body(
            params={"n": 40},
            resources=StepResources(
                partition="shared", n_cpus=1, n_gpus=0,
                memory="8G", time_limit="0:30:00",
            ),
            cfg=cfg, label="x",
        )
        assert "--cpus-per-task=1" in out["body"]

    def test_resources_propagate_into_header(self, cfg):
        step = REGISTRY.get("euclid_verify_photometry")
        custom = StepResources(
            partition="bigmem", n_cpus=32, n_gpus=0,
            memory="128G", time_limit="12:00:00",
        )
        out = step.build_sbatch_body(
            params={"n": 40, "size": 256},
            resources=custom, cfg=cfg, label="x",
        )
        body = out["body"]
        assert "--partition=bigmem" in body
        assert "--cpus-per-task=32" in body
        assert "--mem=128G" in body
        assert "--time=12:00:00" in body

    def test_data_dir_exported(self, cfg):
        step = REGISTRY.get("euclid_verify_photometry")
        out = step.build_sbatch_body(
            params={"n": 1},
            resources=step.defaults, cfg=cfg, label="x",
        )
        assert "EUCLID_POLISH_DATA_DIR" in out["body"]
        assert shlex.quote(cfg.data_dir) in out["body"]

    def test_vis_noise_sample_step_uses_spherical_star_support(self, cfg):
        step = REGISTRY.get("vis_noise_sample")
        assert step.defaults.n_cpus == 1
        out = step.build_sbatch_body(
            params={
                "n_clusters": 36,
                "samples_per_cluster": 2,
                "vis_pixels": 512,
                "seed": 19,
            },
            resources=step.defaults,
            cfg=cfg,
            label="x",
        )
        body = out["body"]
        assert "scripts/fasrc_download_euclid_sky_cutouts.py" in body
        assert "--sampling-mode" in body and "star-support" in body
        assert "--n-clusters" in body and "36" in body
        assert "--samples-per-cluster" in body and "2" in body
        assert "--source-release" in body and "Q1_R1" in body
        default_command = step.build_command({})
        assert default_command[default_command.index("--workers") + 1] == "1"

        explicit = step.build_command({"workers": 3})
        assert explicit[explicit.index("--workers") + 1] == "3"

    def test_archive_field_sample_step_is_serial_and_parent_batched(self, cfg):
        step = REGISTRY.get("archive_field_sample")
        assert step.defaults.n_cpus == 1
        assert step.defaults.n_gpus == 0
        command = step.build_command({})
        assert command[command.index("--sampling-mode") + 1] == "archive-fields"
        assert command[command.index("--vis-pixels") + 1] == "256"
        assert command[command.index("--workers") + 1] == "1"
        assert command[command.index("--source-release") + 1] == "Q1_R1"
        assert "--force-redownload" not in command

        explicit = step.build_command({
            "source_sampling_manifest": "/data/source.json",
            "output_dir": "/data/archive_fields",
        })
        assert "/data/source.json" in explicit
        assert "/data/archive_fields" in explicit

        forced = step.build_command({"force_redownload": "1"})
        assert forced.count("--force-redownload") == 1

    def test_command_args_shell_quoted(self, cfg):
        """Even pathological params shouldn't break sbatch."""
        # Subclass to inject a problematic arg — the public API quotes argv.
        class _DangerStep(FASRCPipelineStep):
            def __init__(self):
                super().__init__(
                    step_id="danger", label="x",
                    defaults=StepResources(),
                )

            def build_command(self, params):
                return ["scripts/x.py", "--name", "has spaces", "--q", "'evil'"]
        out = _DangerStep().build_sbatch_body(
            params={}, resources=StepResources(),
            cfg=cfg, label="x",
        )
        # The dangerous arg must appear quoted.
        assert "'has spaces'" in out["body"]
