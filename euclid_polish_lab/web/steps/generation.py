"""The step that generates synthetic training pairs."""

from __future__ import annotations

import json
import math
import shlex
from typing import Any, ClassVar

from euclid_polish.forward.recipes import RECIPES
from euclid_polish.io.tolerant import comma_list
from euclid_polish.sky.observation.blank_pixels import blank_pixel_releases
from euclid_polish.training.recipe import TrainingRecipe
from euclid_polish_lab.web.helpers import population_calibration
from euclid_polish_lab.web.steps import populations
from euclid_polish_lab.web.steps.base import FASRCPipelineStep
from euclid_polish_lab.web.steps.resources import (
    StepResources,
)
from euclid_polish_lab.web.steps.task_params import TaskParam, given_options, is_blank, is_on

_SPLITS = ("train", "validate", "test")

#: The settings of the scenes and of the PSF, which come from the Config page.
_SCENE_OPTIONS = {
    "star_density_arcmin2": "--star-density-arcmin2",
    "lens_density_arcmin2": "--lens-density-arcmin2",
    "lens_sigma_v_min_kms": "--lens-sigma-v-min-kms",
    "lens_sigma_v_max_kms": "--lens-sigma-v-max-kms",
    "psf_warp_prob": "--psf-warp-prob",
    "psf_warp_alpha_max": "--psf-warp-alpha-max",
    "psf_warp_sigma": "--psf-warp-sigma",
    "saturation_mask_prob": "--saturation-mask-prob",
}


class SyntheticGenerateStep(FASRCPipelineStep):
    """Synthetic training-pair generation for the Synthetic workspace.

    Renders synthetic clean HR scenes (PHZ-conditioned TNG galaxies + stars +
    strong lenses) and forward-models them to dirty Euclid LR with the
    empirical band PSFs, writing clean + HR + dirty TFRecords, with
    ``run_pipeline.py --skip-train``.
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
        TaskParam("blank_pixels", "choice", None,
                  "Release whose blank pixels the images get (blank = "
                  f"{RECIPES['training']['blank_pixels']!r}). A new EuclidPOLISH model trains only on "
                  f"records made with {TrainingRecipe.euclid_polish().observation.blank_pixels!r}.",
                  choices=(*blank_pixel_releases(), "off")),
    )
    log_dir_prefix: ClassVar[str] = "logs/jobs"

    def __init__(self) -> None:
        super().__init__(
            step_id="synthetic_generate",
            label="Generate synthetic training pairs (CPU)",
            job_name="synthetic-data",
            defaults=StepResources(
                partition="shared", n_cpus=16, n_gpus=0,
                memory="64G", time_limit="6:00:00",
            ),
        )

    def banner_line(self, label: str) -> str:
        return f"Web-submitted job: {label}"

    def prepare_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Freeze the active Euclid brightness-radius population into the job."""
        prepared = dict(params)
        galaxies = populations.freeze_galaxies(prepared, "generating fields")
        try:
            prepared["galaxy_density_arcmin2"] = float(galaxies["generation"]["surface_density_arcmin2"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("empirical PHZ galaxy population has no finite density") from exc
        state = population_calibration.star_state()
        stars = state.get("active") or {}
        if not state.get("is_active") or not stars:
            raise ValueError("activate a valid Euclid stellar calibration before generating fields")
        prepared["_star_prior_json"] = json.dumps(stars, separators=(",", ":"))
        star_density = (stars.get("population") or {}).get("density_arcmin2")
        if star_density is not None:
            prepared["star_density_arcmin2"] = float(star_density)
        return prepared

    def prepare_payload_files(
        self,
        params: dict[str, Any],
        *,
        job_name: str,
        relative_log_dir: str,
    ) -> dict[str, str]:
        return populations.stage(params, job_name=job_name, relative_log_dir=relative_log_dir)

    def build_command(self, params: dict[str, Any]) -> list[str]:
        command = [
            "scripts/run_pipeline.py",
            "--ntrain",     str(int(params.get("n_train",    0))),
            "--nvalid",     str(int(params.get("n_valid",    0))),
            "--ntest",      str(int(params.get("n_test",     0))),
            "--image-size", str(int(params.get("image_size", 0))),
            "--skip-train",
        ]
        # Split into words, or the shell of the job would expand what the user typed.
        extra = shlex.split(str(params.get("extra_flags") or ""))
        command += _what_to_rebuild(params, extra)
        if is_on(params, "onthefly_train"):
            command.append("--onthefly-train")
        command += given_options(params, {"blank_pixels": "--blank-pixels"})
        command += extra
        # One worker per CPU. The number of workers decides how a seed is spread over the shards.
        command += ["--gen-workers", str(self.cpus(params))]
        # All digits: the run refuses a density above that of the population, and a rounded one can be.
        command += ["--galaxy-density-arcmin2", f"{_galaxy_density(params):.17g}"]
        command += populations.options(params, "_joint_galaxy_population", "--joint-galaxy-population")
        command += given_options(params, {"tng_dir": "--tng-dir", "tng_properties": "--tng-properties",
                                          "tng_radius_manifest": "--tng-radius-manifest"})
        command += populations.options(params, "_star_prior", "--star-prior")
        for name, option in _SCENE_OPTIONS.items():
            if not is_blank(params.get(name)):
                command += [option, f"{float(params[name]):g}"]
        return command


def _what_to_rebuild(params: dict[str, Any], extra: list[str]) -> list[str]:
    """``--force`` makes everything again and ``--regenerate-splits`` only the named splits; without either,
    a run continues from what is there. The splits can also be among the ``extra`` words."""
    splits = list(dict.fromkeys(name.lower() for name in comma_list(params.get("regenerate_splits"))))
    unknown = [name for name in splits if name not in _SPLITS]
    if unknown:
        raise ValueError("invalid regeneration split(s): " + ", ".join(unknown))
    if is_on(params, "force"):
        if splits:
            raise ValueError("force and targeted split regeneration are mutually exclusive")
        return ["--force"]
    in_extra = any(word.split("=")[0] == "--regenerate-splits" for word in extra)
    return ["--regenerate-splits", ",".join(splits)] if splits and not in_extra else []


def _galaxy_density(params: dict[str, Any]) -> float:
    raw = params.get("galaxy_density_arcmin2")
    if raw is None or is_blank(raw):
        raise ValueError("an activated fitted galaxy density is required; refusing the Config fallback")
    try:
        density = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid TNG density: {raw!r}") from exc
    if not 0.0 <= density < math.inf:
        raise ValueError(f"invalid TNG density: {raw!r}")
    return density
