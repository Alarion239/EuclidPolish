"""Structured observability for FASRC jobs.

Public surface:

  * :class:`Reporter` — emit JSONL events from a running script.
  * :class:`ResourceSampler` — background CPU/GPU utilisation sampler
    that emits ``resource`` events through a :class:`Reporter`.
  * :data:`ENV_EVENTS_PATH` — name of the env var the sbatch template
    sets to point at the per-job events file.

The ledger of the console's cluster jobs, ``JobLog`` and ``JobRecord``, is lab code in
:mod:`euclid_polish.observability.job_log`.
"""

from euclid_polish._moved import moved_attribute
from euclid_polish.observability.reporter import ENV_EVENTS_PATH, Reporter
from euclid_polish.observability.resource_sampler import ResourceSampler

__all__ = [
    "ENV_EVENTS_PATH", "Reporter", "ResourceSampler",
]


def __getattr__(name: str) -> object:
    return moved_attribute(__name__, name)
