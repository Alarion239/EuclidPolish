"""Past-run resource usage and next-run SLURM resource recommendations.

Input is the rows of the job ledger (``list[dict[str, str]]``, the
:class:`~euclid_polish_lab.observability.job_log.JobLog` CSV). Nothing here touches
Flask, the file system or FASRC; ``web/routes/resources.py`` serves the results.

Three layers:

* :func:`normalize_row` — one ledger row → :class:`RunUsage` (numbers parsed
  defensively: blank / garbage → ``None``, never raises), with the step
  profile's amount of work (``units``) and similarity ``key``.
* :func:`recommend` — CPUs / GPUs / memory / time for a planned run from the
  most similar past runs (match levels ``exact`` → ``similar`` → ``step``).
* :func:`summarize_step` — per-step dashboard numbers (state counts, median
  efficiencies, allocated-vs-used CPU/GPU/memory hours).

Array jobs are ONE ledger row whose allocation fields are per task and whose
elapsed is the max over tasks (``web/sacct.py``), so per task is the unit the
advisor recommends in. Which runs count as evidence: ``COMPLETED`` (full
evidence), ``OUT_OF_MEMORY`` (a memory lower bound: it needed more than it
asked for) and ``TIMEOUT`` (a time lower bound: it needed more than it ran);
``FAILED`` / ``CANCELLED`` are errors, not resource problems — counted in the
summaries only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from euclid_polish._lazy import attach

if TYPE_CHECKING:
    from euclid_polish_lab.observability.resource_advisor.basis import Basis as Basis
    from euclid_polish_lab.observability.resource_advisor.basis import select_basis as select_basis
    from euclid_polish_lab.observability.resource_advisor.recommendation import (
        GPU_MEMORY_NOTE as GPU_MEMORY_NOTE,
    )
    from euclid_polish_lab.observability.resource_advisor.recommendation import (
        RESOURCE_FIELDS as RESOURCE_FIELDS,
    )
    from euclid_polish_lab.observability.resource_advisor.recommendation import recommend as recommend
    from euclid_polish_lab.observability.resource_advisor.run_usage import COUNTED_STATES as COUNTED_STATES
    from euclid_polish_lab.observability.resource_advisor.run_usage import RunUsage as RunUsage
    from euclid_polish_lab.observability.resource_advisor.run_usage import latest_counted as latest_counted
    from euclid_polish_lab.observability.resource_advisor.run_usage import newest_first as newest_first
    from euclid_polish_lab.observability.resource_advisor.run_usage import normalize_row as normalize_row
    from euclid_polish_lab.observability.resource_advisor.run_usage import normalize_rows as normalize_rows
    from euclid_polish_lab.observability.resource_advisor.run_usage import normalize_state as normalize_state
    from euclid_polish_lab.observability.resource_advisor.slurm_text import format_memory as format_memory
    from euclid_polish_lab.observability.resource_advisor.slurm_text import format_time as format_time
    from euclid_polish_lab.observability.resource_advisor.slurm_text import parse_memory_mb as parse_memory_mb
    from euclid_polish_lab.observability.resource_advisor.slurm_text import parse_time_s as parse_time_s
    from euclid_polish_lab.observability.resource_advisor.slurm_text import round_memory_gb as round_memory_gb
    from euclid_polish_lab.observability.resource_advisor.slurm_text import round_time_s as round_time_s
    from euclid_polish_lab.observability.resource_advisor.statistics import median as median
    from euclid_polish_lab.observability.resource_advisor.statistics import percentile as percentile
    from euclid_polish_lab.observability.resource_advisor.step_profiles import PROFILES as PROFILES
    from euclid_polish_lab.observability.resource_advisor.step_profiles import StepProfile as StepProfile
    from euclid_polish_lab.observability.resource_advisor.step_profiles import profile_for as profile_for
    from euclid_polish_lab.observability.resource_advisor.step_summary import (
        order_summaries as order_summaries,
    )
    from euclid_polish_lab.observability.resource_advisor.step_summary import summarize_step as summarize_step

__getattr__, __dir__, __all__ = attach(__name__, {
    "basis": ["Basis", "select_basis"],
    "recommendation": ["GPU_MEMORY_NOTE", "RESOURCE_FIELDS", "recommend"],
    "run_usage": ["COUNTED_STATES", "RunUsage", "latest_counted", "newest_first", "normalize_row",
                  "normalize_rows", "normalize_state"],
    "slurm_text": ["format_memory", "format_time", "parse_memory_mb", "parse_time_s",
                   "round_memory_gb", "round_time_s"],
    "statistics": ["median", "percentile"],
    "step_profiles": ["PROFILES", "StepProfile", "profile_for"],
    "step_summary": ["order_summaries", "summarize_step"],
})
