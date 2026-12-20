"""Steps of the TNG50 atlas of galaxies."""

from __future__ import annotations

from typing import Any

from euclid_polish.tng import selection as tng_selection
from euclid_polish.web.steps.base import FASRCPipelineStep
from euclid_polish.web.steps.resources import (
    StepResources,
)
from euclid_polish.web.steps.task_params import TaskParam


class TngSkirtAtlasDownloadStep(FASRCPipelineStep):
    """Bulk-download the whole IllustrisTNG TNG50-1 SKIRT atlas (~1153 galaxies).

    Each galaxy is rendered as Euclid VIS + NISP (Y/J/H) FITS from 5
    orientations; we keep only the dusty frames (20 FITS/galaxy) into
    ``$DATA_DIR/tng_skirt/<subhalo_id>/``. Network-I/O bound, so it runs one
    download thread per allocated CPU. The TNG API token is read on the node
    from ``$TNG_API_KEY`` or ``~/.tng_api_key`` — never from the form.
    """

    task_params = (
        TaskParam("workers", "int", 0,
                  "Download workers (0 = one per allocated CPU).", min=0),
        TaskParam("executor", "choice", "process",
                  "Parallelism backend.", choices=("process", "thread")),
        TaskParam("limit", "int", 0, "Cap on galaxies (0 = all ~1153).", min=0),
        TaskParam("keep_archive", "bool", False,
                  "Keep each .tar.gz beside its FITS."),
        TaskParam("force", "bool", False,
                  "Re-download everything, ignoring .done markers."),
    )

    def __init__(self):
        super().__init__(
            step_id="download_tng_skirt",
            label="Download TNG50 SKIRT atlas (all galaxies, Euclid bands)",
            job_name="tng-atlas",
            defaults=StepResources(
                # ~1153 multi-GB tarballs streamed, filtered to ~20 FITS each.
                # I/O bound → many threads; generous wall-clock for the full set
                # (re-submittable — finished galaxies carry a .done marker).
                partition="shared", n_cpus=16, n_gpus=0,
                memory="32G", time_limit="1-00:00:00",
            ),
            needs_gpu=False,
        )

    def build_command(self, params: dict[str, Any]) -> list[str]:
        # Workers default to one download thread per allocated CPU, but the
        # form can set them independently: the work is network-I/O bound, so a
        # single CPU drives many concurrent transfers — running more workers
        # than CPUs is the cheaper way to saturate the link without allocating
        # extra cores. Blank/0 in the form → fall back to the CPU count.
        n_cpus  = int(params.get("n_cpus", 16) or 16)
        workers = int(params.get("workers", 0) or 0)
        if workers <= 0:
            workers = n_cpus
        cmd = [
            "scripts/fasrc_download_tng_skirt_atlas.py",
            "--workers", str(max(1, workers)),
        ]
        # Parallelism backend: 'process' (default) is true multi-core; 'thread'
        # is lighter but GIL-capped on extraction. Only emit a recognised value.
        executor = str(params.get("executor", "process")).strip().lower()
        if executor in ("process", "thread"):
            cmd += ["--executor", executor]
        # Optional cap on galaxies (blank/0 → all ~1153; small N for a test).
        limit = int(params.get("limit", 0) or 0)
        if limit > 0:
            cmd += ["--limit", str(limit)]
        # Keep each .tar.gz alongside its FITS (default: delete to save disk).
        if str(params.get("keep_archive", "")).strip() in (
                "1", "true", "True", "on", "yes"):
            cmd += ["--keep-archive"]
        # Override: re-download everything, ignoring .done markers. Without
        # it a galaxy still re-downloads when its marker's FITS are missing
        # (integrity check), so a swept atlas self-heals either way.
        if str(params.get("force", "")).strip().lower() in (
                "1", "true", "yes", "on"):
            cmd += ["--force"]
        return cmd


class MeasureTngRadiiStep(FASRCPipelineStep):
    """Measure the centered VIS half-light radius of every atlas frame."""

    task_params = (
        TaskParam("tng_dir", "str", None, "TNG SKIRT atlas dir (blank = default)."),
        TaskParam("tng_properties", "str", None,
                  "TNG properties CSV (blank = default)."),
        TaskParam("tng_radius_manifest", "str", None,
                  "Output radius manifest (blank = default)."),
        TaskParam("tng_parameter_summary", "str", None,
                  "Output parameter summary (blank = default)."),
    )

    def __init__(self):
        super().__init__(
            step_id="measure_tng_radii",
            label="Measure TNG effective radii (all galaxies/orientations)",
            job_name="tng-radii",
            defaults=StepResources(
                partition="shared", n_cpus=4, n_gpus=0,
                memory="16G", time_limit="4:00:00",
            ),
            needs_gpu=False,
        )

    def build_command(self, params: dict[str, Any]) -> list[str]:
        cmd = ["scripts/measure_tng_radii.py"]
        for key, flag in (("tng_dir", "--tng-dir"),
                          ("tng_properties", "--properties"),
                          ("tng_radius_manifest", "--output"),
                          ("tng_parameter_summary", "--summary")):
            value = str(params.get(key, "") or "").strip()
            if value:
                cmd += [flag, value]
        try:
            workers = int(params.get("n_cpus") or self.defaults.n_cpus)
        except (TypeError, ValueError):
            workers = self.defaults.n_cpus
        cmd += ["--workers", str(max(1, workers))]
        return cmd


# Galaxy-selection modes for the grid/stack. The pick happens locally (where
# the histogram property cache lives), and the chosen ids ride to the FASRC job
# via --ids/--id.
_TNG_MODES = ("random", "most_massive", "least_massive", "most_star_forming",
              "least_star_forming", "biggest_radius", "smallest_radius")


def _tng_mode(params: dict[str, Any]) -> str:
    m = str(params.get("mode", "random")).strip().lower()
    return m if m in _TNG_MODES else "random"


def _tng_temperature(params: dict[str, Any]) -> float:
    try:
        t = float(params.get("temperature", 0.3))
    except (TypeError, ValueError):
        t = 0.3
    return min(1.0, max(0.0, t))


def _tng_note(mode: str, temperature: float) -> str:
    pretty = mode.replace("_", " ")
    return pretty if mode == "random" else f"{pretty} · T={temperature:.2f}"


def _tng_select(mode: str, n: int, temperature: float) -> list[str]:
    """Select ``n`` galaxy ids locally by mode (empty if no property cache).

    Looked up on the module at call time so tests can patch
    ``euclid_polish.tng.selection.pick_by_mode``."""
    return tng_selection.pick_by_mode(mode, n, temperature=temperature)


class TngGridStep(FASRCPipelineStep):
    """Render the 5×5 (galaxies × viewpoints) image grid as a CPU job →
    ``_infographics/grid.png``. Band ∈ VIS/Y/J/H/RGB; downsample ×1/×2/×4. The
    5 galaxies are chosen by ``mode`` (random, or the most/least extreme in
    stellar mass / SFR / radius) with a temperature-weighted draw."""

    task_params = (
        TaskParam("band", "choice", "VIS", "Band (RGB = Lupton colour).",
                  choices=("VIS", "Y", "J", "H", "RGB")),
        TaskParam("downsample", "choice", "1", "Downsample factor.",
                  choices=("1", "2", "4")),
        TaskParam("mode", "choice", "random", "Galaxy selection.",
                  choices=_TNG_MODES),
        TaskParam("temperature", "float", 0.3,
                  "Selection temperature (0 = strict extremes).", min=0, max=1),
    )

    def __init__(self):
        super().__init__(
            step_id="tng_grid",
            label="TNG infographic — 5×5 image grid",
            job_name="tng-grid",
            defaults=StepResources(
                # RGB loads up to 5×5×3 frames of 1600² (~0.8 GB) + Lupton
                # intermediates; 16 G is comfortable headroom.
                partition="shared", n_cpus=2, n_gpus=0,
                memory="16G", time_limit="0:30:00",
            ),
            needs_gpu=False,
        )

    def build_command(self, params: dict[str, Any]) -> list[str]:
        band = str(params.get("band", "VIS") or "VIS").upper()
        if band not in ("VIS", "Y", "J", "H", "RGB"):
            band = "VIS"
        downsample = int(params.get("downsample", 1) or 1)
        if downsample not in (1, 2, 4):
            downsample = 1
        mode = _tng_mode(params)
        temperature = _tng_temperature(params)
        cmd = [
            "scripts/fasrc_tng_infographic.py",
            "--mode", "grid", "--save",
            "--band", band,
            "--downsample", str(downsample),
        ]
        ids = _tng_select(mode, 5, temperature)
        if ids:
            cmd += ["--ids", ",".join(ids), "--note", _tng_note(mode, temperature)]
        else:
            # No local property cache yet → random pick on the node. (Render the
            # histograms first to enable the most/least modes.)
            cmd += ["--seed", "-1"]
        return cmd


class TngStackStep(FASRCPipelineStep):
    """Bundle one band's 5 viewpoint frames of a galaxy into a multi-extension
    FITS → ``_infographics/stack.fits``. The galaxy is an explicit id, else
    chosen by ``mode`` (temperature-weighted) like the grid."""

    task_params = (
        TaskParam("band", "choice", "VIS", "Band.", choices=("VIS", "Y", "J", "H")),
        TaskParam("galaxy_id", "str", None,
                  "Subhalo id (blank = pick by mode)."),
        TaskParam("mode", "choice", "random", "Galaxy selection.",
                  choices=_TNG_MODES),
        TaskParam("temperature", "float", 0.3,
                  "Selection temperature (0 = strict extremes).", min=0, max=1),
    )

    def __init__(self):
        super().__init__(
            step_id="tng_stack",
            label="TNG infographic — stacked FITS (5 viewpoints)",
            job_name="tng-stack",
            defaults=StepResources(
                partition="shared", n_cpus=1, n_gpus=0,
                memory="8G", time_limit="0:20:00",
            ),
            needs_gpu=False,
        )

    def build_command(self, params: dict[str, Any]) -> list[str]:
        band = str(params.get("band", "VIS") or "VIS").upper()
        if band not in ("VIS", "Y", "J", "H"):
            band = "VIS"
        cmd = [
            "scripts/fasrc_tng_infographic.py",
            "--mode", "stack", "--save",
            "--band", band,
        ]
        gid = str(params.get("galaxy_id", "")).strip()
        if gid:
            cmd += ["--id", gid]
            return cmd
        # No explicit id → pick one by mode (temperature-weighted).
        mode = _tng_mode(params)
        temperature = _tng_temperature(params)
        ids = _tng_select(mode, 1, temperature)
        if ids:
            cmd += ["--id", ids[0]]
        else:
            cmd += ["--seed", "-1"]      # no cache → random pick on the node
        return cmd
