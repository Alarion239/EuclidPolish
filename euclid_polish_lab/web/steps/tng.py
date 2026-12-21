"""Steps of the TNG50 atlas of galaxies."""

from __future__ import annotations

from typing import Any

from euclid_polish_lab.tng import selection as tng_selection
from euclid_polish_lab.web.steps.base import FASRCPipelineStep
from euclid_polish_lab.web.steps.resources import (
    StepResources,
)
from euclid_polish_lab.web.steps.task_params import TaskParam, given_options, is_on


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
        # The work waits on the network, so more workers than CPUs pay off. Without a number: one per CPU.
        command = [
            "scripts/fasrc_download_tng_skirt_atlas.py",
            "--workers", str(self.setting(params, "workers") or self.cpus(params)),
            "--executor", self.setting(params, "executor"),
        ]
        limit = self.setting(params, "limit")
        if limit > 0:
            command += ["--limit", str(limit)]
        if is_on(params, "keep_archive"):
            command.append("--keep-archive")
        if is_on(params, "force"):
            command.append("--force")
        return command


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
        options = given_options(params, {"tng_dir": "--tng-dir",
                                         "tng_properties": "--properties",
                                         "tng_radius_manifest": "--output",
                                         "tng_parameter_summary": "--summary"})
        return ["scripts/measure_tng_radii.py", *options, "--workers", str(self.cpus(params))]


_TNG_MODES = ("random", "most_massive", "least_massive", "most_star_forming",
              "least_star_forming", "biggest_radius", "smallest_radius")


class _ChosenGalaxies(FASRCPipelineStep):
    """A picture of galaxies that are chosen here, where the table of their properties is."""

    def choose(self, params: dict[str, Any], count: int) -> list[str]:
        """The ids of ``count`` galaxies; empty without the table, and then the job chooses at random."""
        return tng_selection.pick_by_mode(self.setting(params, "mode"), count,
                                          temperature=self.setting(params, "temperature"))


class TngGridStep(_ChosenGalaxies):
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
        command = [
            "scripts/fasrc_tng_infographic.py",
            "--mode", "grid", "--save",
            "--band", self.setting(params, "band"),
            "--downsample", self.setting(params, "downsample"),
        ]
        ids = self.choose(params, 5)
        if not ids:
            return [*command, "--seed", "-1"]
        mode = self.setting(params, "mode")
        note = mode.replace("_", " ")
        if mode != "random":
            note += f" · T={self.setting(params, 'temperature'):.2f}"
        return [*command, "--ids", ",".join(ids), "--note", note]


class TngStackStep(_ChosenGalaxies):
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
        command = [
            "scripts/fasrc_tng_infographic.py",
            "--mode", "stack", "--save",
            "--band", self.setting(params, "band"),
        ]
        galaxy = self.setting(params, "galaxy_id")
        ids = self.choose(params, 1) if galaxy is None else [galaxy]
        return [*command, "--id", ids[0]] if ids else [*command, "--seed", "-1"]
