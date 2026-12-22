"""Record the command lines that the console builds for the training step.

The forms are those that the Models > Train page and the Runs > Steps card send for the kept networks: a
continued and a forked EuclidPOLISH, a new one with the production recipe, and POLISH. Run it with the code
whose commands are the reference: ``python -m tests.golden.make_training_commands_golden``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest import mock

from euclid_polish_lab.web import job_config
from euclid_polish_lab.web.steps import training
from tests.golden.old_defaults import OLD_DEFAULTS

REFERENCE = Path(__file__).with_name("training_commands.json")

#: What the Train page sends with every batch.
BATCH = {"forward_onthefly": "1", "batch_size": "4", "hr_crop_size": "256", "crops_per_field": "8",
         "psf_subset": "64", "target_psf_fwhm_arcsec": "0.066", "array_max_parallel": "4", "base_seed": "1725614255"}
FAST = {"xla": "1", "bf16": "1"}
SLOW = {"xla": "0", "bf16": "0"}
SCALES = [[128, 2, 3, 1.0], [128, 3, 6, 1.0], [128, 6, 12, 1.0], [128, 12, 24, 1.0], [128, 24, 48, 1.0],
          [128, 48, 64, 1.0]]
EUCLID_POLISH = {
    "loss": "l2", "num_res_blocks": 16, "asinh_knees": [0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000],
    "output_knee": 10, "learn_output_knee": True, "loss_floor": 1.0, "isotropy_penalty": 0.5,
    "isotropy_knee": 0.01, "isotropy_scales": SCALES, "isotropy_tolerance": 0.05, "blank_pixels": "dr1"}
PRODUCTION = EUCLID_POLISH | {
    "real_equivariance": 0.3, "real_equivariance_tiles": "data/real/tiles.npy", "real_equivariance_batch": 2,
    "real_equivariance_ramp": [0.223333, 0.446667], "real_equivariance_mask": [4, 4]}
FORMS: dict[str, dict[str, str]] = {
    "continue member_279 by some steps": {
        "mode": "continue", "members": "member_279", "continue_basis": "extra", "extra_steps": "20000",
        **BATCH, **FAST},
    "continue member_279 to a step": {
        "mode": "continue", "members": "member_279", "continue_basis": "target", "target_steps": "1900000",
        "evaluate_every": "5000", "milestones": "1000000, 1500000", **BATCH, **FAST},
    "continue two members with other data": {
        "mode": "continue", "members": "member_279,member_284", "continue_basis": "extra", "extra_steps": "20000",
        "member_spec": json.dumps([{"smooth_light_prob": 0.2}, {"nisp_artefacts": "real"}]), **BATCH, **FAST},
    "fork member_279": {
        "mode": "fork", "fork_from": "member_279", "fork_track": "psnr", "count": "1", "steps": "1000000",
        "member_spec": json.dumps([{"loss": "l2", "smooth_light_prob": 0.2, "blank_pixels": "dr1_light2"}]),
        **BATCH, **FAST},
    "fork member_279 twice, from its lowest loss": {
        "mode": "fork", "fork_from": "member_279", "fork_track": "loss", "count": "2", "steps": "200000",
        "member_spec": json.dumps([{"loss": "l2"}, {"loss": "l2", "seed": 7}]), **BATCH, **SLOW},
    "add with the production recipe": {
        "mode": "add", "count": "1", "steps": "900000", "evaluate_every": "5000",
        "member_spec": json.dumps([PRODUCTION]), **BATCH, **FAST},
    "add EuclidPOLISH for 15 million steps": {
        "mode": "add", "count": "1", "steps": "15000000", "evaluate_every": "5000",
        "milestones": "200000,500000,1000000,2000000,4000000,8000000,15000000",
        "member_spec": json.dumps([EUCLID_POLISH | {"seed": 2898473870, "icnr": False}]),
        **BATCH, **FAST},
    "add POLISH at two knees": {
        "mode": "add", "count": "2", "steps": "70000",
        "member_spec": json.dumps([{"loss": "l2", "asinh_knee": 3000, "num_res_blocks": 32, "icnr": True},
                                   {"loss": "l1", "num_res_blocks": 32}]), **BATCH, **SLOW},
    "add POLISH with every flag": {
        "count": "1", "steps": "200000", "num_res_blocks": "8", "batch_size": "2", "evaluate_every": "500",
        "milestones": "1000, 2000", "loss": "l2", "asinh_knee": "10", "icnr": "1", "xla": "on", "bf16": "true",
        "target_psf_fwhm_arcsec": "0.1", "array_max_parallel": "1", "base_seed": "7"},
    "add POLISH with another schedule": {
        "count": "1", "base_seed": "7", "forward_onthefly": "1", "psf_subset": "32", "psf_warp_prob": "0.5",
        "saturation_mask_prob": "0.25", "lr_peak": "0.0005", "lr_warmup_steps": "100", "plateau_lr_enabled": "1"},
    "add with the defaults": {"base_seed": "7"},
}


def command(form: dict[str, str]) -> list[str]:
    """The program and its arguments for a form of the Train page, with a System > Config that holds the old defaults."""
    step = training.EnsembleTrainStep()
    config = job_config.JobConfig(**OLD_DEFAULTS)
    with (mock.patch.object(job_config, "load", lambda: config),
          mock.patch.object(training, "next_member_names",
                            lambda _folder, count: [f"member_{300 + i}" for i in range(count)]),
          mock.patch.object(training, "submitted_member_names", set),
          mock.patch.object(training.population_calibration, "active_star", lambda: {"fingerprint": "stars"})):
        params = job_config.with_fasrc_params("ensemble_train", step.fill_task_params(form))
        return step.build_command(step.prepare_params(params))


def describe() -> dict[str, Any]:
    """Every form and its command."""
    return {name: {"form": form, "command": command(form)} for name, form in FORMS.items()}


if __name__ == "__main__":
    REFERENCE.write_text(json.dumps(describe(), indent=1) + "\n", encoding="utf-8")
