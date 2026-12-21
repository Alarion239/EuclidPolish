"""The base class of the cluster jobs a page can submit."""

from __future__ import annotations

import contextlib
import json
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from euclid_polish_lab.web import fasrc_config
from euclid_polish_lab.web.cluster.durations import parse_duration_s
from euclid_polish_lab.web.steps.resources import (
    GPU_TEST_MAX_CPUS_PER_GPU,
    GPU_TEST_MAX_TIME_S,
    GPU_TEST_PARTITION,
    StepResources,
)
from euclid_polish_lab.web.steps.script import render_sbatch_body
from euclid_polish_lab.web.steps.task_params import TaskParam, TaskParamError, is_blank


@dataclass
class FASRCPipelineStep(ABC):
    """One submittable FASRC job.

    Subclasses implement :meth:`build_command` to produce the Python
    command line that runs on the remote node and declare the knobs it
    reads as :attr:`task_params`. Everything else (SLURM header, conda
    setup, log layout, runtime banner) is shared via
    :meth:`build_sbatch_body`.
    """

    #: The step-specific knobs :meth:`build_command` reads.
    task_params: ClassVar[tuple[TaskParam, ...]] = ()

    #: Stable id used in URLs (``/api/fasrc/steps/<step_id>/submit``).
    step_id:   str
    #: Human label shown in the UI.
    label:     str
    #: Default SLURM allocation. Overridable per-submission via the form.
    defaults:  StepResources
    #: True iff this job needs GPUs (used by the form to enable/disable the gpu count field).
    needs_gpu: bool = False
    #: If set, the CPU count is locked to this value at submit time and
    #: the UI hides the corresponding form field. Use when the underlying
    #: work is single-threaded and asking SLURM for extra cores just
    #: wastes the allocation.
    fixed_cpus: int | None = None
    #: GPU equivalent of ``fixed_cpus``. Ensemble members are ordinary
    #: single-device models, so allocating extra GPUs to one array task would
    #: reserve hardware the trainer never uses.
    fixed_gpus: int | None = None
    #: Simple, stable SLURM job name (what the user sees in squeue/sacct
    #: and the log filenames). Describes WHAT the job does, independent of
    #: any pipeline grouping, so it survives feature reshuffles. Falls back
    #: to ``step_id`` when unset; the timestamp suffix keeps log paths
    #: unique per submission.
    job_name:  str | None = None
    #: Conda env to activate for this step. ``None`` uses the cluster default
    #: (``cfg.conda_env_path``). Set to an absolute env path or a named env
    #: when a step needs an isolated environment.
    conda_env: str | None = None
    #: A second partition the form may pick instead of ``defaults.partition``
    #: for test runs (``GPU_TEST_PARTITION``); ``None`` = fixed partition.
    test_partition: str | None = None

    def partition_for(self, requested: Any) -> str:
        """The partition a submission runs on: the step's own, or its
        ``test_partition`` when the form asks for exactly that one."""
        if self.test_partition and str(requested or "").strip() == self.test_partition:
            return self.test_partition
        return self.defaults.partition

    def fit_resources(self, resources: StepResources) -> StepResources:
        """``resources`` within its partition's rules. On ``GPU_TEST_PARTITION``
        enough MIG slices are requested to carry the CPUs (the job uses only
        the first, see ``render_sbatch_body``); a time limit over the
        partition's 12 h raises ``ValueError``."""
        if resources.partition != GPU_TEST_PARTITION:
            return resources
        if (parse_duration_s(resources.time_limit) or 0.0) > GPU_TEST_MAX_TIME_S:
            raise ValueError(f"{GPU_TEST_PARTITION} allows at most 12:00:00, "
                             f"not {resources.time_limit}")
        resources.n_gpus = max(int(resources.n_gpus),
                               math.ceil(int(resources.n_cpus) / GPU_TEST_MAX_CPUS_PER_GPU))
        return resources

    def setting(self, params: Mapping[str, Any], name: str) -> Any:
        """The typed value of a task param, or its default where ``params`` has none."""
        param = next(param for param in self.task_params if param.name == name)
        raw = params.get(name)
        return param.default if is_blank(raw) else param.parse(raw)

    def cpus(self, params: Mapping[str, Any]) -> int:
        """The CPUs of the allocation."""
        return max(1, int(params.get("n_cpus") or self.defaults.n_cpus))

    @abstractmethod
    def build_command(self, params: dict[str, Any]) -> list[str]:
        """Return the Python command (argv) to run inside the sbatch script.

        ``params`` is a flat dict of form values; subclasses pick out
        whatever step-specific knobs they need. Return value is a list
        of shell-safe tokens — :meth:`build_sbatch_body` joins them with
        spaces and shell-quotes individually.
        """

    def task_param_schema(self) -> list[dict[str, Any]]:
        """``task_params`` in the C5 wire shape."""
        return [param.to_dict() for param in self.task_params]

    def fill_task_params(self, form: Mapping[str, Any]) -> dict[str, Any]:
        """``form`` with absent and blank task params resolved per the schema.

        An absent value takes the schema ``default``; so does an explicitly
        blank (empty/whitespace) one, unless the param's ``blank`` policy is
        ``"unset"`` or it has no default — then it is stored as ``""`` (the
        step's own "unset" meaning, never a whitespace string ``int()``
        chokes on). A ``required`` param refuses a blank value, and an
        absent one without a default. Present values are validated
        (:meth:`TaskParam.parse`) and kept as posted, so the job DB/history
        keep the exact form strings. Raises :class:`TaskParamError` on the
        first invalid value.
        """
        out = dict(form)
        for param in self.task_params:
            if param.name in out and not is_blank(out[param.name]):
                param.parse(out[param.name])
                continue
            posted_blank = param.name in out
            if param.required and (posted_blank or param.default is None):
                raise TaskParamError(f"{param.name}: is required")
            if param.default is None or (posted_blank and param.blank == "unset"):
                if posted_blank:
                    out[param.name] = ""
                continue
            out[param.name] = param.form_value(param.default)
        return out

    def last_task_params(
        self, history: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Typed task params of the newest ``COMPLETED`` run in ``history``.

        ``history`` is :meth:`JobLog.history_for_step` (newest first). Only
        schema names are returned; a blank stored value becomes ``None``, a
        ``prefill=False`` param (a seed drawn at submit when blank) is always
        ``None``, and a value the current schema refuses is dropped. ``None``
        when the step never completed.
        """
        by_name = {param.name: param for param in self.task_params}
        for row in history:
            if str(row.get("state") or "").strip().upper() != "COMPLETED":
                continue
            try:
                stored = json.loads(row.get("params_json") or "{}")
            except (TypeError, json.JSONDecodeError):
                continue
            # An imported run was not submitted from a form: what is known of it is a part at most.
            if not isinstance(stored, dict) or "_source" in stored:
                continue
            out: dict[str, Any] = {}
            for name, raw in stored.items():
                param = by_name.get(name)
                if param is None:
                    continue
                if is_blank(raw) or not param.prefill:
                    out[name] = None
                    continue
                with contextlib.suppress(TaskParamError):
                    out[name] = param.parse(raw)
            return out
        return None

    def prepare_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Resolve submission-time values before rendering and logging.

        Most steps are already fully specified by their form values.  Array
        steps override this hook to freeze values that every task must share
        (member names and the base seed, for example).
        """
        return dict(params)

    def prepare_payload_files(
        self,
        params: dict[str, Any],
        *,
        job_name: str,
        relative_log_dir: str,
    ) -> dict[str, str]:
        """Stage large immutable inputs beside the generated job script.

        Implementations may replace large in-memory parameters with short
        repo-relative file paths in ``params``.  The submission helper writes
        the returned path/content pairs over SSH before calling ``sbatch``.
        """
        del params, job_name, relative_log_dir
        return {}

    def array_shape(self, params: dict[str, Any]) -> tuple[int, int] | None:
        """Return ``(task_count, max_parallel)`` for an array submission."""
        return None

    # ------------------------------------------------------------------ #

    #: The folder of the log files.
    log_dir_prefix:  ClassVar[str] = "logs/pipeline"

    def banner_line(self, label: str) -> str:
        """First echo line of the sbatch banner.

        Overrideable so each step family stays grep-searchable in the logs
        (``Pipeline step:`` vs ``Web-submitted job:`` etc.).
        """
        return f"Pipeline step: {self.step_id} — {label}"

    def build_sbatch_body(
        self,
        *,
        params: dict[str, Any],
        resources: StepResources,
        cfg: fasrc_config.FasrcConfig,
        label: str,
        relative_log_dir: str | None = None,
    ) -> dict[str, Any]:
        """Render the full sbatch script + the relative log paths.

        Returns :func:`render_sbatch_body`'s dict plus ``params`` (the
        prepared params) and ``payload_files``. Thin wrapper that picks the
        log dir and job-name shape from the step and delegates to
        :func:`render_sbatch_body`.
        """
        log_dir   = relative_log_dir or self.log_dir_prefix
        ts        = time.strftime("%Y%m%d-%H%M%S")
        job_name  = f"{self.job_name or self.step_id}-{ts}"
        prepared = self.prepare_params(params)
        payload_files = self.prepare_payload_files(
            prepared,
            job_name=job_name,
            relative_log_dir=log_dir,
        )
        built = render_sbatch_body(
            job_name=job_name,
            relative_log_dir=log_dir,
            resources=resources,
            cfg=cfg,
            cmd_argv=self.build_command(prepared),
            banner_line=self.banner_line(label),
            step_id=self.step_id,
            conda_env_path=self.conda_env,
            array_shape=self.array_shape(prepared),
            gpus_used=self.fixed_gpus,
        )
        built["params"] = prepared
        built["payload_files"] = payload_files
        return built
