"""The step that renders one object for the poster."""

from __future__ import annotations

import json
from typing import Any

from euclid_polish_lab.web.helpers import population_calibration
from euclid_polish_lab.web.steps import populations
from euclid_polish_lab.web.steps.base import FASRCPipelineStep
from euclid_polish_lab.web.steps.resources import (
    StepResources,
)
from euclid_polish_lab.web.steps.task_params import TaskParam


class PosterCutoutStep(FASRCPipelineStep):
    """Generate one random star, lens, TNG galaxy, or full field as
    a clean 4-band HR FITS → ``_poster/poster_cutout.fits`` (+ a preview PNG).
    For the poster — the idealized, PSF-free, noise-free ground-truth object;
    field mode adds its mock-Euclid stack and the production model's SR.
    Galaxies (lens/tng/field) and stars (star/field) come from the active
    populations, as for synthetic generation. TNG-backed modes need the
    downloaded SKIRT atlas, which is why the job runs on the node. Blank seed
    re-rolls each submit."""

    task_params = (
        TaskParam("mode", "choice", "tng", "Object kind.",
                  choices=("star", "lens", "tng", "field")),
        TaskParam("image_size", "int", 0, "HR side in pixels (0 = default).",
                  min=0),
        TaskParam("seed", "int", None, "Seed (blank = re-roll each submit).",
                  prefill=False),
    )

    def __init__(self):
        super().__init__(
            step_id="poster_cutout",
            label="Poster — random object cutout (clean 4-band FITS)",
            job_name="poster-cutout",
            defaults=StepResources(
                partition="shared", n_cpus=2, n_gpus=0,
                memory="48G", time_limit="0:45:00",
            ),
            needs_gpu=False,
        )

    def prepare_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Freeze the activated population artifacts the mode draws from."""
        prepared = dict(params)
        mode = prepared["mode"] = self.setting(prepared, "mode")
        if mode in ("lens", "tng", "field"):
            populations.freeze_galaxies(prepared, f"rendering a poster {mode}")
        if mode in ("star", "field"):
            stars = population_calibration.active_star()
            if not stars:
                raise ValueError("activate a valid Euclid stellar calibration before "
                                 f"rendering a poster {mode}")
            prepared["_star_prior_json"] = json.dumps(stars, separators=(",", ":"), sort_keys=True)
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
        command = ["scripts/fasrc_poster_cutout.py", "--mode", self.setting(params, "mode"), "--save"]
        side = self.setting(params, "image_size")
        if side > 0:
            command += ["--image-size", str(side)]
        seed = self.setting(params, "seed")
        command += ["--seed", str(-1 if seed is None else seed)]
        command += populations.options(params, "_joint_galaxy_population", "--joint-galaxy-population")
        command += populations.options(params, "_star_prior", "--star-prior")
        return command
