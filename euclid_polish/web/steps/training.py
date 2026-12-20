"""The step that trains models."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from collections.abc import Mapping
from typing import Any

from euclid_polish.ensemble_registry import default_ensemble_dir, next_member_names
from euclid_polish.training.kinds import RETIRED
from euclid_polish.training.settings import GROUP_OF
from euclid_polish.web import fasrc_jobs
from euclid_polish.web.helpers import population_calibration
from euclid_polish.web.steps.base import FASRCPipelineStep
from euclid_polish.web.steps.resources import (
    GPU_TEST_PARTITION,
    StepResources,
)
from euclid_polish.web.steps.task_params import TaskParam
from euclid_polish.web.steps.training_settings import (
    FLAG_SETTINGS,
    LIVE_SETTINGS,
    SETTING_PARAMS,
    check_settings,
    member_spec_flags,
    setting_flags,
    uses_live_forward,
)

_MEMBER_NAME = re.compile(r"member_(\d+)")


def _names(raw: Any) -> list[str]:
    """The names of a comma-separated text."""
    return [name.strip() for name in str(raw or "").split(",") if name.strip()]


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
        names.update(_names(params.get("member_names")))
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

    # The settings that /config owns are not among them
    # (job_config.FASRC_STEP_PARAMS; a posted value overrides them here).
    task_params = (
        TaskParam("mode", "choice", "add",
                  "add = new models, continue = train existing ones, "
                  "fork = new models from an existing model's weights.",
                  choices=("add", "continue", "fork")),
        TaskParam("count", "int", None,
                  "New models (blank = 5 for add, 1 for fork).", min=1),
        TaskParam("members", "str", None,
                  "Comma-separated models to continue (continue mode)."),
        TaskParam("continue_basis", "choice", "extra",
                  "Continue by extra steps or up to an absolute target.",
                  choices=("extra", "target")),
        TaskParam("extra_steps", "int", 50_000,
                  "Extra steps per continued model.", min=1),
        TaskParam("target_steps", "int", None,
                  "Absolute step target (continue_basis = target).", min=1),
        TaskParam("fork_from", "str", None, "Model to fork from (fork mode)."),
        TaskParam("fork_track", "choice", "psnr",
                  "Checkpoint track to fork from.", choices=("psnr", "loss")),
        *SETTING_PARAMS,
        TaskParam("member_spec", "json", None,
                  "Settings of single models, as a list with one entry per model, "
                  'e.g. [{"loss":"l2"},{}].'),
        TaskParam("base_seed", "int", None,
                  "Base seed (blank = fresh entropy, recorded per model).",
                  prefill=False),
        TaskParam("array_max_parallel", "int", 2,
                  "Models training at once.", min=1),
    )

    def __init__(self) -> None:
        super().__init__(
            step_id="ensemble_train",
            label="Train models",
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
    def _continued(params: Mapping[str, Any]) -> list[str]:
        """The models to continue, each once."""
        names = list(dict.fromkeys(_names(params.get("members"))))
        if not names:
            raise ValueError("continue mode needs at least one member")
        return names

    def _count(self, params: Mapping[str, Any]) -> int:
        """How many new models the job makes."""
        return self.setting(params, "count") or (1 if self.setting(params, "mode") == "fork" else 5)

    def prepare_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Check the form as the training program will, and fix what all tasks of the job share."""
        prepared = {name: value for name, value in params.items() if name not in RETIRED}
        mode = self.setting(prepared, "mode")
        if mode == "continue":
            names = self._continued(prepared)
            prepared["members"] = ",".join(names)
        else:
            count = self._count(prepared)
            names = after_claimed(next_member_names(default_ensemble_dir(), count),
                                  submitted_member_names())
            prepared["count"] = count
            prepared["member_names"] = ",".join(names)
        prepared["loss"] = check_settings(params, models=len(names), new_network=mode == "add")
        if str(prepared.get("base_seed", "")).strip() in ("", "-1"):
            prepared["base_seed"] = secrets.randbits(32)
        prepared["array_count"] = len(names)
        prepared["array_max_parallel"] = min(self.setting(prepared, "array_max_parallel"), len(names))
        stars = population_calibration.active_star()
        if stars:
            prepared["_star_prior_json"] = json.dumps(
                stars, separators=(",", ":"), sort_keys=True,
            )
        elif uses_live_forward(prepared):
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

    def _job_flags(self, params: Mapping[str, Any]) -> list[str]:
        """Which models the job trains, and how long."""
        mode = self.setting(params, "mode")
        if mode == "continue":
            names = ["--members", ",".join(self._continued(params))]
            if self.setting(params, "continue_basis") == "extra":
                return [*names, "--extra-steps", str(self.setting(params, "extra_steps"))]
            target = self.setting(params, "target_steps")
            if target is None:
                raise ValueError("continue_basis=target needs target_steps")
            return [*names, "--target-steps", str(target)]
        count = self._count(params)
        # ``prepare_params`` allocates the names, past those of jobs that are still on the cluster.
        names = _names(params.get("member_names")) or next_member_names(default_ensemble_dir(), count)
        if len(names) != count:
            raise ValueError("prepared member names do not match count")
        argv = ["--count", str(count), "--member-names", ",".join(names),
                "--steps", str(self.setting(params, "steps"))]
        if mode == "fork":
            source = self.setting(params, "fork_from")
            if not source:
                raise ValueError("fork mode needs a member to fork from (fork_from)")
            argv += ["--fork-from", source, "--fork-track", self.setting(params, "fork_track")]
        return argv

    def build_command(self, params: dict[str, Any]) -> list[str]:
        mode = self.setting(params, "mode")
        # The live settings do nothing for a job on stored records; those of System > Config come with
        # every form. A forked or continued model has the depth of its checkpoint.
        skipped = {"steps"} | (set() if uses_live_forward(params) else LIVE_SETTINGS)
        skipped |= set() if mode == "add" else {"num_res_blocks"}

        def flags(*groups: str) -> list[str]:
            return setting_flags(params, (name for name in FLAG_SETTINGS
                                          if GROUP_OF[name] in groups and name not in skipped))

        return ["scripts/train_ensemble.py", "--mode", mode, *self._job_flags(params),
                *flags("network", "loss", "penalties", "execution"),
                *self._star_prior_flags(params), *flags("observation", "scene"),
                *member_spec_flags(params), *self._task_flags(params), *flags("schedule")]

    @staticmethod
    def _star_prior_flags(params: Mapping[str, Any]) -> list[str]:
        """The stars of the live forward model, as a file beside the job script or in the command itself."""
        if params.get("_star_prior_file"):
            return ["--star-prior-file", str(params["_star_prior_file"])]
        if params.get("_star_prior_json"):
            return ["--star-prior-json", str(params["_star_prior_json"])]
        return []

    def _task_flags(self, params: Mapping[str, Any]) -> list[str]:
        """What the tasks of the job share: the seed, and that each trains one model."""
        # Blank and -1 let the program draw the seed.
        seeded = str(params.get("base_seed", "")).strip() not in ("", "-1")
        argv = ["--base-seed", str(self.setting(params, "base_seed"))] if seeded else []
        return [*argv, "--array-task"] if int(params.get("array_count", 1) or 1) > 1 else argv
