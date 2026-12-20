"""The SLURM allocation of a cluster job."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _normalize_memory(mem: str) -> str:
    """Give a bare-number SLURM memory string a gigabyte unit.

    SLURM reads a unitless ``--mem`` as MEGABYTES, so a memory field set to
    ``"16"`` silently becomes 16 MB — far too little for Python+TensorFlow to
    even import, and the job is OOM-killed before it prints a single line
    (a real, baffling footgun: the wrapper banner appears, then nothing).
    On these nodes a bare number always means gigabytes, so append ``G`` when
    no letter unit is present. Values that already carry a unit (``64G``,
    ``64GB``, ``512M``) pass through unchanged; blank stays blank.
    """
    s = str(mem).strip()
    if not s or s[-1].isalpha():        # already has a K/M/G/T(B) unit letter
        return s
    return s + "G"


#: FASRC's test GPU partition: A100 MIG 3g.20gb slices, free in fairshare
#: (billing weight 0), at most 12 h, and fewer than 8 CPUs per GPU — so a
#: job asks for enough slices to carry its CPUs and runs on the first.
GPU_TEST_PARTITION = "gpu_test"
GPU_TEST_MAX_CPUS_PER_GPU = 7
GPU_TEST_MAX_TIME_S = 12 * 3600


@dataclass
class StepResources:
    """One SLURM allocation profile.

    Mirrors the fields the user can edit in the web form. Numeric fields
    are kept as ints/strings so the form's POST values can flow through
    with minimal munging.
    """

    partition:   str = "shared"
    n_cpus:      int = 4
    n_gpus:      int = 0
    memory:      str = "16G"
    time_limit:  str = "2:00:00"

    def __post_init__(self) -> None:
        self.memory = _normalize_memory(self.memory)

    def to_dict(self) -> dict[str, Any]:
        return {
            "partition":  self.partition,
            "n_cpus":     int(self.n_cpus),
            "n_gpus":     int(self.n_gpus),
            "memory":     self.memory,
            "time_limit": self.time_limit,
        }

    @classmethod
    def from_form(cls, form: dict[str, Any], defaults: StepResources) -> StepResources:
        """Build from a Flask form (string-valued), filling gaps with ``defaults``."""
        def _get(k: str, fallback: Any) -> Any:
            v = form.get(k)
            if v is None or (isinstance(v, str) and v.strip() == ""):
                return fallback
            return v
        try:
            return cls(
                partition=str(_get("partition", defaults.partition)),
                n_cpus=int(_get("n_cpus", defaults.n_cpus)),
                n_gpus=int(_get("n_gpus", defaults.n_gpus)),
                memory=str(_get("memory", defaults.memory)),
                time_limit=str(_get("time_limit", defaults.time_limit)),
            )
        except (TypeError, ValueError) as e:
            raise ValueError(f"invalid resource field: {e}") from e

    @classmethod
    def from_form_strict(cls, form: dict[str, Any]) -> StepResources:
        """Build from a Flask form, *rejecting* blank resource fields.

        Used by the pipeline-step submit endpoint after the
        history-driven-defaults UI change: there is no implicit
        fallback to a step's defaults anymore. If the form has no
        precedent in the CSV log and the user typed nothing, the
        submit must error out rather than silently allocate something
        the user didn't consent to.

        ``partition``, ``memory``, ``time_limit`` are required strings;
        ``n_cpus`` and ``n_gpus`` are required integers (``n_gpus=0``
        is fine, but blank is not).
        """
        missing: list[str] = []
        def _required(k: str) -> str:
            v = form.get(k)
            if v is None or (isinstance(v, str) and v.strip() == ""):
                missing.append(k)
                return ""
            return v if isinstance(v, str) else str(v)
        partition  = _required("partition")
        n_cpus_s   = _required("n_cpus")
        n_gpus_s   = _required("n_gpus")
        memory     = _required("memory")
        time_limit = _required("time_limit")
        if missing:
            raise ValueError(
                "missing required resource field(s): " + ", ".join(missing)
                + " — enter a value or pick a previous run to prefill"
            )
        try:
            return cls(
                partition=partition,
                n_cpus=int(n_cpus_s),
                n_gpus=int(n_gpus_s),
                memory=memory,
                time_limit=time_limit,
            )
        except (TypeError, ValueError) as e:
            raise ValueError(f"invalid resource field: {e}") from e
