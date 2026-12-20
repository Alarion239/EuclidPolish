"""The step that trains models."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import secrets
from typing import Any

from euclid_polish.config import Config
from euclid_polish.ensemble_registry import default_ensemble_dir, next_member_names
from euclid_polish.training.kinds import LOSSES, POLISH
from euclid_polish.web import fasrc_jobs
from euclid_polish.web.helpers import population_calibration
from euclid_polish.web.steps.base import FASRCPipelineStep
from euclid_polish.web.steps.resources import (
    GPU_TEST_PARTITION,
    StepResources,
)
from euclid_polish.web.steps.task_params import TaskParam

_MEMBER_NAME = re.compile(r"member_(\d+)")
#: What the form offers for the loss over several knees; the second is the one that networks have.
_KNEE_LOSSES = ("plain", "balanced")


def submitted_member_names() -> set[str]:
    """Member names recorded ``add``/``fork`` training submissions claimed.

    They exist on FASRC (training or finished) before the local registry sees
    them — the registry learns a member only when it is pulled — so a second
    batch submitted before the pull must not reuse them."""
    names: set[str] = set()
    for row in fasrc_jobs.DB.list_by_step("ensemble_train"):
        try:
            params = json.loads(row.get("params_json") or "{}")
        except ValueError:
            continue
        if str(params.get("mode", "add") or "add") not in ("add", "fork"):
            continue
        names |= {n.strip() for n in str(params.get("member_names", "")).split(",") if n.strip()}
    return names


def after_claimed(names: list[str], claimed: set[str]) -> list[str]:
    """A fresh consecutive block of member names, moved past every claimed
    index (never backwards; unparseable claims are ignored)."""
    indices = [int(m.group(1)) for n in claimed if (m := _MEMBER_NAME.fullmatch(n))]
    first = _MEMBER_NAME.fullmatch(names[0]) if names else None
    if not indices or first is None:
        return list(names)
    start = max(int(first.group(1)), max(indices) + 1)
    return [f"member_{i:02d}" for i in range(start, start + len(names))]


class EnsembleTrainStep(FASRCPipelineStep):
    """Ensemble training with one independent model per SLURM array task.

    Shells out to ``scripts/train_ensemble.py``:

    * ``add`` — create N NEW members (fresh names allocated from the LOCAL
      registry at submit time, so archived/tombstoned indices are never
      reused) and train only them;
    * ``continue`` — train selected existing members either ``extra_steps``
      more each or up to one absolute ``target_steps`` checkpoint (warm cosine
      restart over each member's new absolute total);
    * ``fork`` — create N new members initialized from an existing member's
      weights (psnr or loss track), step 0, fresh optimizer + LR schedule.

    Scores on the held-out test fields are a local job and not part of these
    cluster jobs. Periodic validation within each training run remains.
    """

    # LR schedule, plateau guard and PSF-warp knobs come from /config
    # (job_config.FASRC_STEP_PARAMS; a posted value overrides them here).
    task_params = (
        TaskParam("mode", "choice", "add",
                  "add = new members, continue = train existing ones, "
                  "fork = new members from an existing member's weights.",
                  choices=("add", "continue", "fork")),
        TaskParam("count", "int", None,
                  "New members (blank = 5 for add, 1 for fork).", min=1),
        TaskParam("members", "str", None,
                  "Comma-separated members to continue (continue mode)."),
        TaskParam("continue_basis", "choice", "extra",
                  "Continue by extra steps or up to an absolute target.",
                  choices=("extra", "target")),
        TaskParam("extra_steps", "int", 50_000,
                  "Extra steps per continued member.", min=1),
        TaskParam("target_steps", "int", None,
                  "Absolute step target (continue_basis = target).", min=1),
        TaskParam("steps", "int", Config.DEFAULT_TRAIN_STEPS,
                  "Training steps for new members.", min=1),
        TaskParam("fork_from", "str", None, "Member to fork from (fork mode)."),
        TaskParam("fork_track", "choice", "psnr",
                  "Checkpoint track to fork from.", choices=("psnr", "loss")),
        TaskParam("num_res_blocks", "int", None,
                  f"Trunk depth of new members (blank = "
                  f"{Config.DEFAULT_NUM_RES_BLOCKS}).", min=1),
        TaskParam("batch_size", "int", None,
                  "Examples per update (blank = trainer default).", min=1),
        TaskParam("evaluate_every", "int", None,
                  f"Validation period in steps (blank = "
                  f"{Config.DEFAULT_EVALUATE_EVERY}).", min=1),
        TaskParam("milestones", "str", None,
                  "Comma-separated steps whose state each member keeps for good "
                  "(milestones/step_N/), each a multiple of evaluate_every."),
        TaskParam("loss", "choice", "l1", "Run-wide loss.", choices=LOSSES[POLISH]),
        TaskParam("noise_aug", "float", 0.0,
                  "Extra read-noise augmentation (RN units).", min=0),
        TaskParam("bootstrap", "float", 0.0,
                  "Bootstrap resampling fraction (0 = off).", min=0, max=1),
        TaskParam("asinh_knee", "float", None,
                  "Single asinh knee in e⁻ (blank = per-band 100 e⁻).", min=0),
        TaskParam("asinh_knees", "str", None,
                  "Comma-separated knees (e⁻) for a multi-knee member, "
                  "e.g. 0.001,0.01,0.1,1,10,100,1000,10000."),
        TaskParam("output_knee", "float", None,
                  "Multi-knee: output one image stretched at this knee (e⁻).",
                  min=0),
        TaskParam("knee_loss", "choice", "plain",
                  "Multi-knee channel weighting.", choices=_KNEE_LOSSES),
        TaskParam("target_psf_fwhm_arcsec", "float", None,
                  "Target Gaussian PSF FWHM (blank = config default).",
                  min=0, max=float(Config.TARGET_PSF_FWHM_MAX_ARCSEC)),
        TaskParam("icnr", "bool", False,
                  "ICNR-initialise the pixel-shuffle convs (add only)."),
        TaskParam("xla", "bool", False,
                  "Compile the training step with XLA (training only)."),
        TaskParam("bf16", "bool", False,
                  "Residual blocks in bfloat16 while training (inference "
                  "stays float32)."),
        TaskParam("starless", "bool", False,
                  "Starless regime (erase stars); default starfull."),
        TaskParam("forward_onthefly", "bool", False,
                  "Live forward model (PSF + noise re-drawn each visit)."),
        TaskParam("psf_subset", "int", None,
                  "Per-member PSF bag size (on-the-fly; blank/0 = trainer "
                  "default).", min=0),
        TaskParam("crops_per_field", "int", None,
                  "Crops per field visit (on-the-fly; blank/0 = default).", min=0),
        TaskParam("hr_crop_size", "int", None,
                  "HR crop side (on-the-fly; blank/0 = default).", min=0),
        TaskParam("member_spec", "json", None,
                  'Per-member override list, e.g. [{"loss":"l2"},{}].'),
        TaskParam("base_seed", "int", None,
                  "Base seed (blank = fresh entropy, recorded per member).",
                  prefill=False),
        TaskParam("array_max_parallel", "int", 2,
                  "Array tasks running at once.", min=1),
    )

    def __init__(self) -> None:
        super().__init__(
            step_id="ensemble_train",
            label="Train ensemble (N members, distinct seeds)",
            job_name="ensemble-train",
            # 16 CPUs (one A100 node's share): after the 2026-10-14
            # forward-model speed-up and the on-device stretch, the live input
            # pipeline delivers ~685 crops/s at 16 crops per field on 16 Ice
            # Lake CPUs, 1.8x the ~380 an A100 step (XLA + bf16, depth 16,
            # batch 4) consumes; 8 crops per field gives ~360.
            defaults=StepResources(
                partition="gpu", n_cpus=16, n_gpus=1,
                memory="32G", time_limit="48:00:00",
            ),
            needs_gpu=True,
            fixed_gpus=1,
            test_partition=GPU_TEST_PARTITION,
        )

    @staticmethod
    def _members(params: dict[str, Any]) -> list[str]:
        return list(dict.fromkeys(
            name.strip()
            for name in str(params.get("members", "")).split(",")
            if name.strip()
        ))

    @staticmethod
    def _uses_forward_onthefly(params: dict[str, Any]) -> bool:
        """Whether any run-wide or per-member recipe uses the live forward."""
        run_wide = str(params.get("forward_onthefly", "")).strip().lower() in (
            "1", "true", "yes", "on",
        )
        raw_spec = str(params.get("member_spec", "") or "").strip()
        if not raw_spec:
            return run_wide
        try:
            spec = json.loads(raw_spec)
        except json.JSONDecodeError as exc:
            raise ValueError(f"per-member spec is not valid JSON: {exc}") from exc
        if not isinstance(spec, list) or not all(
            isinstance(item, dict) for item in spec
        ):
            raise ValueError(
                "per-member spec must be a JSON list of objects, one per member"
            )
        return run_wide or any(
            bool(item.get("forward_onthefly")) for item in spec
        )

    def prepare_params(self, params: dict[str, Any]) -> dict[str, Any]:
        prepared = dict(params)
        mode = str(prepared.get("mode", "add") or "add").strip()
        if mode == "continue":
            names = self._members(prepared)
            if not names:
                raise ValueError("continue mode needs at least one member")
            prepared["members"] = ",".join(names)
        else:
            count = int(prepared.get("count", prepared.get("n_members", 0)) or
                        (1 if mode == "fork" else 5))
            if count <= 0:
                raise ValueError("member count must be positive")
            names = after_claimed(next_member_names(default_ensemble_dir(), count),
                                  submitted_member_names())
            prepared["count"] = count
            prepared["member_names"] = ",".join(names)
        if str(prepared.get("base_seed", "")).strip() in ("", "-1"):
            prepared["base_seed"] = secrets.randbits(32)
        prepared["array_count"] = len(names)
        requested = int(prepared.get("array_max_parallel", 2) or 2)
        prepared["array_max_parallel"] = max(1, min(requested, len(names)))
        uses_forward_onthefly = self._uses_forward_onthefly(prepared)
        stars = population_calibration.active_star()
        if stars:
            prepared["_star_prior_json"] = json.dumps(
                stars, separators=(",", ":"), sort_keys=True,
            )
        elif uses_forward_onthefly:
            raise ValueError(
                "activate a valid Euclid stellar calibration before "
                "on-the-fly training"
            )
        return prepared

    def prepare_payload_files(
        self,
        params: dict[str, Any],
        *,
        job_name: str,
        relative_log_dir: str,
    ) -> dict[str, str]:
        """Stage immutable live-forward inputs outside the SLURM argv."""
        payload_files: dict[str, str] = {}
        for source_key, path_key, hash_key, fingerprint_key, suffix in (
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

    def array_shape(self, params: dict[str, Any]) -> tuple[int, int] | None:
        count = int(params.get("array_count", 1) or 1)
        if count <= 1:
            return None
        return count, int(params["array_max_parallel"])

    def build_command(self, params: dict[str, Any]) -> list[str]:
        mode = str(params.get("mode", "add") or "add").strip()
        steps = int(params.get("steps", Config.DEFAULT_TRAIN_STEPS) or
                    Config.DEFAULT_TRAIN_STEPS)
        cmd = ["scripts/train_ensemble.py", "--mode", mode]
        batch_size = str(params.get("batch_size", "")).strip()
        if batch_size:
            with contextlib.suppress(ValueError):
                cmd += ["--batch-size", str(int(float(batch_size)))]
        if mode == "continue":
            members = self._members(params)
            if not members:
                raise ValueError("continue mode needs at least one member")
            basis = str(params.get("continue_basis", "extra") or
                        "extra").strip()
            cmd += ["--members", ",".join(members)]
            if basis == "target":
                target_steps = int(params.get("target_steps", 0) or 0)
                if target_steps <= 0:
                    raise ValueError("target_steps must be positive")
                cmd += ["--target-steps", str(target_steps)]
            elif basis == "extra":
                extra_steps = int(
                    params.get("extra_steps", 50_000) or 50_000,
                )
                if extra_steps <= 0:
                    raise ValueError("extra_steps must be positive")
                cmd += ["--extra-steps", str(extra_steps)]
            else:
                raise ValueError(
                    "continue_basis must be 'extra' or 'target'",
                )
        else:
            # add / fork create members → allocate names from the LOCAL
            # registry now (tombstones must never be reused, and the remote
            # dir still holds archived members' directories).
            count = int(params.get("count", params.get("n_members", 0)) or
                        (1 if mode == "fork" else 5))
            names = [name.strip() for name in
                     str(params.get("member_names", "")).split(",")
                     if name.strip()]
            if not names:
                # ``build_sbatch_body`` always prepares explicit names first;
                # keep direct command construction useful for CLI/tests.
                names = next_member_names(default_ensemble_dir(), count)
            if len(names) != count:
                raise ValueError("prepared member names do not match count")
            cmd += ["--count", str(count),
                    "--member-names", ",".join(names),
                    "--steps", str(steps)]
            if mode == "add":
                # Trunk depth for the NEW members (mixed-depth ensembles are
                # supported; fork inherits its source's depth instead).
                blocks = str(params.get("num_res_blocks", "")).strip()
                if blocks:
                    with contextlib.suppress(ValueError):
                        cmd += ["--num-res-blocks", str(int(blocks))]
            if mode == "fork":
                cmd += ["--fork-from",
                        str(params.get("fork_from", "")).strip(),
                        "--fork-track",
                        str(params.get("fork_track", "psnr") or "psnr")]
        # Diversity knobs: run-wide loss norm / extra-noise / bootstrap, plus
        # the per-member JSON override list (validated here so a typo 400s at
        # submit instead of burning a queued GPU job on an argparse exit).
        loss = str(params.get("loss", "")).strip()
        if loss in LOSSES[POLISH]:
            cmd += ["--loss", loss]
        for flag, key in (("--noise-aug", "noise_aug"),
                          ("--bootstrap", "bootstrap")):
            val = str(params.get(key, "")).strip()
            if val not in ("", "0", "0.0"):
                with contextlib.suppress(ValueError):
                    cmd += [flag, f"{float(val):g}"]
        # Per-member asinh stretch knee (electrons) — a fresh-member (add)
        # normalization knob; blank/0/default-100 → unset (per-band 100 e⁻).
        knee = str(params.get("asinh_knee", "")).strip()
        if knee not in ("", "0", "0.0", "100", "100.0"):
            with contextlib.suppress(ValueError):
                cmd += ["--asinh-knee", f"{float(knee):g}"]
        # Multi-knee member (add only): stretch at every knee; optionally one
        # output image scored at every knee, channels balanced or plain.
        knees = str(params.get("asinh_knees", "") or "").strip()
        if knees:
            try:
                values = [float(token) for token in knees.split(",")
                          if token.strip()]
            except ValueError as exc:
                raise ValueError(f"asinh_knees must be numbers: {knees!r}") from exc
            if not values or any(v <= 0 for v in values):
                raise ValueError("asinh_knees must be positive electrons")
            cmd += ["--asinh-knees", ",".join(f"{v:g}" for v in values)]
            output_knee = str(params.get("output_knee", "") or "").strip()
            if output_knee:
                cmd += ["--output-knee", f"{float(output_knee):g}"]
            knee_loss = str(params.get("knee_loss", "") or "").strip()
            if knee_loss and knee_loss != "plain":
                if knee_loss not in _KNEE_LOSSES:
                    raise ValueError(f"knee_loss must be one of {_KNEE_LOSSES}")
                cmd += ["--knee-loss", knee_loss]
        evaluate_every = str(params.get("evaluate_every", "") or "").strip()
        if evaluate_every:
            with contextlib.suppress(ValueError):
                cmd += ["--evaluate-every", str(int(float(evaluate_every)))]
        milestones = str(params.get("milestones", "") or "").replace(" ", "").strip(",")
        if milestones:
            if not all(part.isdigit() for part in milestones.split(",")):
                raise ValueError("milestones must be comma-separated whole steps")
            cmd += ["--milestones", milestones]
        target_fwhm = str(params.get("target_psf_fwhm_arcsec", "")).strip()
        if target_fwhm != "":
            with contextlib.suppress(ValueError):
                cmd += ["--target-psf-fwhm-arcsec", f"{float(target_fwhm):g}"]
        # ICNR init: checkerboard-free sub-pixel upsampler (add members only).
        if str(params.get("icnr", "")).strip().lower() in (
                "1", "true", "yes", "on"):
            cmd += ["--icnr"]
        # Faster training steps: XLA and bfloat16 residual blocks.
        for key in ("xla", "bf16"):
            if str(params.get(key, "")).strip().lower() in (
                    "1", "true", "yes", "on"):
                cmd += [f"--{key}"]
        # Star regime (default starfull: reconstruct stars). Starless — erase
        # them — is the opt-in, so only that case emits the flag.
        if str(params.get("starless", "0")).strip().lower() in (
            "1", "true", "yes", "on"):
            cmd += ["--starless", "1"]
        star_prior_file = str(params.get("_star_prior_file", "") or "").strip()
        if star_prior_file:
            cmd += ["--star-prior-file", star_prior_file]
        elif params.get("_star_prior_json"):
            cmd += ["--star-prior-json", str(params["_star_prior_json"])]
        # Live forward model: full-field PSF+noise re-realization per visit.
        run_wide_forward = str(
            params.get("forward_onthefly", "")
        ).strip().lower() in ("1", "true", "yes", "on")
        if run_wide_forward:
            cmd += ["--forward-onthefly", "1"]
        if self._uses_forward_onthefly(params):
            for flag, key in (("--psf-subset", "psf_subset"),
                              ("--crops-per-field", "crops_per_field"),
                              ("--hr-crop-size", "hr_crop_size")):
                val = str(params.get(key, "")).strip()
                if val not in ("", "0"):
                    with contextlib.suppress(ValueError):
                        cmd += [flag, str(int(float(val)))]
            for flag, key in (("--psf-warp-prob", "psf_warp_prob"),
                              ("--psf-warp-alpha-max", "psf_warp_alpha_max"),
                              ("--psf-warp-sigma", "psf_warp_sigma"),
                              ("--saturation-mask-prob",
                               "saturation_mask_prob")):
                val = str(params.get(key, "")).strip()
                if val != "":
                    with contextlib.suppress(ValueError):
                        cmd += [flag, f"{float(val):g}"]
        member_spec = str(params.get("member_spec", "")).strip()
        if member_spec:
            try:
                spec = json.loads(member_spec)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"per-member spec is not valid JSON: {e}") from e
            if not isinstance(spec, list) or not all(
                    isinstance(o, dict) for o in spec):
                raise ValueError("per-member spec must be a JSON list of "
                                 "objects, one per member (e.g. "
                                 '[{"loss":"l2"},{"noise_aug":1}])')
            cmd += ["--member-spec", json.dumps(spec)]
        # Fixed base seed → fully reproducible ensemble; blank / -1 → entropy
        # (the value used is still recorded on each member's provenance).
        base_seed = str(params.get("base_seed", "")).strip()
        if base_seed not in ("", "-1"):
            with contextlib.suppress(ValueError):
                cmd += ["--base-seed", str(int(base_seed))]
        if int(params.get("array_count", 1) or 1) > 1:
            cmd.append("--array-task")
        # LR schedule + plateau-guard knobs, injected from the /config page via
        # FASRC_STEP_PARAMS. Passed through verbatim as --lr-* / --plateau-lr-*
        # flags (train_ensemble.py's argparse validates/typechecks them).
        for name in ("lr_peak", "lr_final", "lr_warmup_steps",
                     "plateau_lr_enabled", "plateau_lr_factor",
                     "plateau_lr_patience", "plateau_lr_min_delta",
                     "plateau_lr_min_delta_rel",
                     "plateau_lr_cooldown", "plateau_lr_min_lr",
                     "plateau_lr_metric", "plateau_rollback_min_gap",
                     "plateau_lr_recovery"):
            val = str(params.get(name, "")).strip()
            if val:
                cmd += [f"--{name.replace('_', '-')}", val]
        return cmd
