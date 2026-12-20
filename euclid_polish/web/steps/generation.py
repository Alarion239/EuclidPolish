"""The step that generates synthetic training pairs."""

from __future__ import annotations

import contextlib
import hashlib
import json
import shlex
from dataclasses import dataclass
from typing import Any, ClassVar

from euclid_polish.web.helpers import population_calibration
from euclid_polish.web.steps.base import FASRCPipelineStep
from euclid_polish.web.steps.resources import (
    StepResources,
)
from euclid_polish.web.steps.task_params import TaskParam


@dataclass
class RunPipelineStep(FASRCPipelineStep):
    """A ``scripts/run_pipeline.py`` job.

    Subclasses set ``defaults`` (resources) and ``skip_flags``; the
    argv shape (--ntrain / --nvalid / --ntest / --image-size + extra) is
    shared. Generation is decoupled from training — no --batch-size / --steps
    (those were an artifact of when generation flowed straight into a train
    step; training now goes exclusively through ``EnsembleTrainStep``).
    """

    #: Extra ``--skip-…`` flags appended to the run_pipeline.py argv.
    #: Stored as a tuple so instances stay hashable (the dataclass
    #: ``defaults`` field is mutable, but this one is set per-class).
    skip_flags:        tuple[str, ...] = ()

    log_dir_prefix:  ClassVar[str] = "logs/jobs"

    def banner_line(self, label: str) -> str:
        return f"Web-submitted job: {label}"

    def build_command(self, params: dict[str, Any]) -> list[str]:
        # ``.get`` rather than ``[…]`` so missing keys don't blow up the
        # script renderer (the counts and image size are injected from
        # /config via ``job_config.FASRC_STEP_PARAMS``).
        cmd = [
            "scripts/run_pipeline.py",
            "--ntrain",     str(int(params.get("n_train",    0))),
            "--nvalid",     str(int(params.get("n_valid",    0))),
            "--ntest",      str(int(params.get("n_test",     0))),
            "--image-size", str(int(params.get("image_size", 0))),
        ]
        cmd.extend(self.skip_flags)
        # ``extra_flags`` predates the structured split selector. The old Sky
        # page mirrored the target into this channel (so a pre-upgrade Flask
        # process could still forward the run_pipeline CLI option); the SPA
        # no longer does, but a ``--regenerate-splits`` already in the extra
        # flags is still detected so the option is emitted only once.
        extra = (params.get("extra_flags") or "").strip()
        extra_tokens = shlex.split(extra) if extra else []
        extra_has_regenerate_splits = any(
            token == "--regenerate-splits" or
            token.startswith("--regenerate-splits=")
            for token in extra_tokens
        )
        # Default: cache-first resume. ``force`` rebuilds everything, while
        # ``regenerate_splits`` deletes and rebuilds only the named splits;
        # run_pipeline leaves every unselected split entirely untouched.
        force = str(params.get("force", "")).strip().lower() in (
            "1", "true", "yes", "on")
        regenerate_raw = str(params.get("regenerate_splits", "")).strip()
        regenerate_splits = list(dict.fromkeys(
            part.strip().lower() for part in regenerate_raw.split(",")
            if part.strip()
        ))
        invalid_splits = [split_name for split_name in regenerate_splits
                          if split_name not in ("train", "validate", "test")]
        if invalid_splits:
            raise ValueError(
                "invalid regeneration split(s): " + ", ".join(invalid_splits))
        if force and regenerate_splits:
            raise ValueError(
                "force and targeted split regeneration are mutually exclusive")
        if force:
            cmd.append("--force")
        elif regenerate_splits and not extra_has_regenerate_splits:
            cmd += ["--regenerate-splits", ",".join(regenerate_splits)]
        # On-the-fly training reads clean_train directly and builds LR+target
        # live — generate the train split as clean-only (no hr, no dirty);
        # validate/test keep the full triple. Stale hr/dirty_train are deleted.
        if str(params.get("onthefly_train", "")).strip().lower() in (
                "1", "true", "yes", "on"):
            cmd.append("--onthefly-train")
        # Free-form user-supplied flags. ``shlex.split`` so individual
        # tokens get re-quoted by ``render_sbatch_body`` instead of being
        # smuggled in as one shell-expandable string.
        cmd.extend(extra_tokens)
        return cmd


class SyntheticGenerateStep(RunPipelineStep):
    """Synthetic training-pair generation for the Synthetic workspace.

    Renders synthetic clean HR scenes (PHZ-conditioned TNG galaxies + stars +
    strong lenses) and forward-models them to dirty Euclid LR with the
    empirical band PSFs, writing clean + HR + dirty TFRecords. Runs
    ``run_pipeline.py --skip-train`` as a dedicated, knob-bearing step
    card on Synthetic › Status / Records.
    """

    # Scene counts, image size, densities and PSF knobs come from /config.
    task_params = (
        TaskParam("force", "bool", False,
                  "Regenerate every split from scratch."),
        TaskParam("regenerate_splits", "str", None,
                  "Comma list of splits to rebuild (train,validate,test); "
                  "excludes force."),
        TaskParam("onthefly_train", "bool", False,
                  "Train split clean-only (on-the-fly training)."),
        TaskParam("extra_flags", "str", None,
                  "Extra run_pipeline.py flags."),
        TaskParam("tng_dir", "str", None, "TNG SKIRT atlas dir (blank = default)."),
        TaskParam("tng_properties", "str", None,
                  "TNG properties CSV (blank = default)."),
        TaskParam("tng_radius_manifest", "str", None,
                  "TNG radius manifest (blank = default)."),
    )

    def __init__(self) -> None:
        super().__init__(
            step_id="synthetic_generate",
            label="Generate synthetic training pairs (CPU)",
            job_name="synthetic-data",
            defaults=StepResources(
                partition="shared", n_cpus=16, n_gpus=0,
                memory="64G", time_limit="6:00:00",
            ),
            skip_flags=("--skip-train",),
        )

    def prepare_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Freeze the active Euclid brightness-radius population into the job."""
        prepared = super().prepare_params(params)
        joint_status = population_calibration.joint_galaxy_state()
        joint = joint_status.get("active") or {}
        if not joint_status.get("is_active") or not joint:
            raise ValueError(
                "activate the Euclid VIS 2FWHM × Sérsic-R_e galaxy fit before "
                "generating fields"
            )
        prepared["_joint_galaxy_population_json"] = json.dumps(
            joint, separators=(",", ":"), sort_keys=True,
        )
        try:
            prepared["galaxy_density_arcmin2"] = float(
                joint["generation"]["surface_density_arcmin2"]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "empirical PHZ galaxy population has no finite density"
            ) from exc
        star_status = population_calibration.star_state()
        stars = star_status.get("active") or {}
        if not star_status.get("is_active") or not stars:
            raise ValueError(
                "activate a valid Euclid stellar calibration before "
                "generating fields"
            )
        prepared["_star_prior_json"] = json.dumps(
            stars, separators=(",", ":")
        )
        population = stars.get("population") or {}
        if population.get("density_arcmin2") is not None:
            prepared["star_density_arcmin2"] = float(
                population["density_arcmin2"]
            )
        return prepared

    def prepare_payload_files(
        self,
        params: dict[str, Any],
        *,
        job_name: str,
        relative_log_dir: str,
    ) -> dict[str, str]:
        """Move frozen population artifacts out of the process argv.

        Linux limits each individual ``execve`` argument to roughly 128 KiB.
        The magnitude-conditioned Euclid population artifact is larger than
        that, so embedding it in ``--joint-galaxy-population-json`` prevents
        Python from starting.  Persist both population inputs next to the job
        script and pass only their short paths to ``run_pipeline.py``.
        """
        payload_files: dict[str, str] = {}
        for source_key, path_key, hash_key, fingerprint_key, suffix in (
            (
                "_joint_galaxy_population_json",
                "_joint_galaxy_population_file",
                "_joint_galaxy_population_sha256",
                "_joint_galaxy_population_fingerprint",
                "galaxy-population",
            ),
            (
                "_star_prior_json",
                "_star_prior_file",
                "_star_prior_sha256",
                "_star_prior_fingerprint",
                "star-population",
            ),
        ):
            content = str(params.pop(source_key, "") or "").strip()
            if not content:
                continue
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            payload = json.loads(content)
            relative_path = (
                f"{relative_log_dir}/{job_name}.{suffix}.{digest[:12]}.json"
            )
            params[path_key] = relative_path
            params[hash_key] = digest
            if payload.get("fingerprint"):
                params[fingerprint_key] = str(payload["fingerprint"])
            payload_files[relative_path] = content + "\n"
        return payload_files

    def build_command(self, params: dict[str, Any]) -> list[str]:
        # Parallelise generation across the allocated CPUs: one worker process
        # per CPU takes small shards of the combined generate+forward pass in
        # whole waves (the worker count fixes the shard plan a seed replays).
        cmd = super().build_command(params)
        try:
            workers = int(params.get("n_cpus") or self.defaults.n_cpus)
        except (TypeError, ValueError):
            workers = self.defaults.n_cpus
        cmd += ["--gen-workers", str(max(1, workers))]
        # One empirical PHZ draw supplies each TNG morphology's redshift while
        # preserving the calibrated observed radius and VIS 2FWHM anchor.
        raw_tng_density = params.get("galaxy_density_arcmin2")
        if raw_tng_density in (None, ""):
            raise ValueError(
                "an activated fitted galaxy density is required; refusing "
                "the Config fallback"
            )
        try:
            tng_density = float(raw_tng_density)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"invalid TNG density: {raw_tng_density!r}"
            ) from exc
        if not (0.0 <= tng_density < float("inf")):
            raise ValueError(f"invalid TNG density: {raw_tng_density!r}")
        # This value is also embedded at full precision in the activated
        # population payload and checked as a hard upper bound by the remote
        # simulator.  The default ``:g`` precision can round the CLI value up
        # past that identical bound (for example 372.831718745... becomes
        # 372.832), so preserve enough digits for an exact float round trip.
        cmd += ["--galaxy-density-arcmin2", f"{tng_density:.17g}"]
        joint_population_file = str(
            params.get("_joint_galaxy_population_file", "") or ""
        ).strip()
        joint_population = str(
            params.get("_joint_galaxy_population_json", "") or ""
        ).strip()
        if joint_population_file:
            cmd += ["--joint-galaxy-population-file", joint_population_file]
        elif joint_population:
            cmd += ["--joint-galaxy-population-json", joint_population]
        for key, flag in (("tng_dir", "--tng-dir"),
                          ("tng_properties", "--tng-properties"),
                          ("tng_radius_manifest", "--tng-radius-manifest")):
            value = str(params.get(key, "") or "").strip()
            if value:
                cmd += [flag, value]
        star_prior_file = str(
            params.get("_star_prior_file", "") or ""
        ).strip()
        if star_prior_file:
            cmd += ["--star-prior-file", star_prior_file]
        elif params.get("_star_prior_json"):
            cmd += ["--star-prior-json", str(params["_star_prior_json"])]
        # Scene-population and forward-PSF knobs (from /config). Emit only when
        # supplied so direct programmatic callers can still rely on CLI
        # defaults. The warp is realised while each dirty exposure is rendered;
        # no warped kernels are precomputed or stored.
        for param, flag in (("star_density_arcmin2", "--star-density-arcmin2"),
                            ("lens_density_arcmin2", "--lens-density-arcmin2"),
                            ("lens_sigma_v_min_kms", "--lens-sigma-v-min-kms"),
                            ("lens_sigma_v_max_kms", "--lens-sigma-v-max-kms"),
                            ("psf_warp_prob",        "--psf-warp-prob"),
                            ("psf_warp_alpha_max",   "--psf-warp-alpha-max"),
                            ("psf_warp_sigma",       "--psf-warp-sigma"),
                            ("saturation_mask_prob",
                             "--saturation-mask-prob")):
            val = params.get(param)
            if val not in (None, ""):
                with contextlib.suppress(TypeError, ValueError):
                    cmd += [flag, f"{float(val):g}"]
        return cmd
