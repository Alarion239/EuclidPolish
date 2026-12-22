"""Steps that read the Euclid archive and make the PSFs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from euclid_polish.sky.observation.psf_wings import AS_MEASURED, PSF_WINGS
from euclid_polish_lab.psf.star_clusters import PSF_MIN_STARS_PER_CLUSTER, PSF_STARS_PER_CLUSTER
from euclid_polish_lab.sky.observation.psf_extraction import EXTRACTION_RECIPES, LEGACY
from euclid_polish_lab.web.steps.base import FASRCPipelineStep
from euclid_polish_lab.web.steps.resources import (
    StepResources,
)
from euclid_polish_lab.web.steps.task_params import (
    TaskParam,
    TaskParamError,
    given_options,
    is_blank,
    is_on,
)


def _require_own_folder(params: Mapping[str, Any], correction: str) -> None:
    """Raise :class:`TaskParamError` if a job with ``correction`` would write to the folder in use."""
    if is_blank(params.get("output_dir")):
        raise TaskParamError(f"output_dir: is required with {correction}, because the default folder holds "
                             "the files that records and training use")


class VISNoiseSampleStep(FASRCPipelineStep):
    """Download independent source-maskable VIS samples across Q1 support."""

    task_params = (
        TaskParam("n_clusters", "int", 44, "Star-footprint k-means clusters "
                  "(one sampling region each).", min=1),
        TaskParam("samples_per_cluster", "int", 1,
                  "VIS samples drawn per cluster.", min=1),
        TaskParam("vis_pixels", "int", 2560, "VIS sample side (0.1″ pixels).",
                  min=16),
        TaskParam("workers", "int", 1, "Parallel download workers.", min=1),
        TaskParam("seed", "int", 42, "Sampling seed."),
        TaskParam("source_release", "str", "Q1_R1", "Euclid archive release."),
        TaskParam("star_support_csv", "str", None,
                  "Star catalog defining the support (blank = default)."),
        TaskParam("sampling_manifest", "str", None,
                  "Sampling-plan manifest path (blank = default)."),
        TaskParam("output_dir", "str", None, "Output directory (blank = default)."),
        TaskParam("regenerate_catalog", "bool", False,
                  "Rebuild the sampling plan instead of reusing it."),
    )

    def __init__(self):
        super().__init__(
            step_id="vis_noise_sample",
            label="Sample real VIS noise fields (star-footprint k-means)",
            job_name="vis-noise-samples",
            defaults=StepResources(
                partition="shared", n_cpus=1, n_gpus=0,
                memory="16G", time_limit="4:00:00",
            ),
            needs_gpu=False,
        )

    def build_command(self, params: dict[str, Any]) -> list[str]:
        command = [
            "scripts/fasrc_download_euclid_sky_cutouts.py",
            "--sampling-mode", "star-support",
            "--n-clusters", str(self.setting(params, "n_clusters")),
            "--samples-per-cluster", str(self.setting(params, "samples_per_cluster")),
            "--vis-pixels", str(self.setting(params, "vis_pixels")),
            "--workers", str(self.setting(params, "workers")),
            "--seed", str(self.setting(params, "seed")),
            "--source-release", self.setting(params, "source_release"),
        ]
        command += given_options(params, {"star_support_csv": "--star-support-csv",
                                          "sampling_manifest": "--sampling-manifest",
                                          "output_dir": "--output-dir"})
        if is_on(params, "regenerate_catalog"):
            command.append("--regenerate-catalog")
        return command


class ArchiveFieldSampleStep(FASRCPipelineStep):
    """Derive compact matched four-band fields from the frozen VIS parents."""

    task_params = (
        TaskParam("workers", "int", 1, "Parallel download workers.", min=1),
        TaskParam("source_release", "str", "Q1_R1", "Euclid archive release."),
        TaskParam("source_sampling_manifest", "str", None,
                  "Frozen VIS sampling plan (blank = default)."),
        TaskParam("sampling_manifest", "str", None,
                  "Archive-field manifest path (blank = default)."),
        TaskParam("output_dir", "str", None, "Output directory (blank = default)."),
        TaskParam("regenerate_catalog", "bool", False,
                  "Rebuild the field plan instead of reusing it."),
        TaskParam("force_redownload", "bool", False,
                  "Re-download every bundle (needs its own confirmation)."),
    )

    def __init__(self):
        super().__init__(
            step_id="archive_field_sample",
            label="Download matched multipoint Euclid archive fields (44 × 5)",
            job_name="archive-fields",
            defaults=StepResources(
                partition="shared", n_cpus=1, n_gpus=0,
                memory="8G", time_limit="4:00:00",
            ),
            needs_gpu=False,
        )

    def build_command(self, params: dict[str, Any]) -> list[str]:
        command = [
            "scripts/fasrc_download_euclid_sky_cutouts.py",
            "--sampling-mode", "archive-fields",
            "--vis-pixels", "256",
            "--workers", str(self.setting(params, "workers")),
            "--source-release", self.setting(params, "source_release"),
        ]
        command += given_options(params, {"source_sampling_manifest": "--source-sampling-manifest",
                                          "sampling_manifest": "--sampling-manifest",
                                          "output_dir": "--output-dir"})
        if is_on(params, "regenerate_catalog"):
            command.append("--regenerate-catalog")
        if is_on(params, "force_redownload"):
            command.append("--force-redownload")
        return command


class EuclidQueryStep(FASRCPipelineStep):
    # Defaults are the last real catalogue run (10,000 stars, 18 ≤ VIS ≤ 19,
    # S/N ≥ 50). A blank cut means "no cut"; a blank count is the default.
    task_params = (
        TaskParam("num_stars", "int", 10_000,
                  "Brightest N stars to keep.", min=1),
        TaskParam("magnitude_min", "float", 18.0,
                  "Brightest VIS magnitude kept (blank = no bright cut).",
                  blank="unset"),
        TaskParam("magnitude_limit", "float", 19.0,
                  "Faintest VIS magnitude kept (blank = no faint cut).",
                  blank="unset"),
        TaskParam("snr_min", "float", 50.0,
                  "Minimum VIS S/N (blank = no cut).", min=0, blank="unset"),
    )

    def __init__(self):
        super().__init__(
            step_id="euclid_query",
            label="Query Euclid catalog (brightest N)",
            job_name="star-catalog",
            defaults=StepResources(
                partition="shared", n_cpus=1, n_gpus=0,
                memory="4G", time_limit="30:00",
            ),
            needs_gpu=False,
        )

    def build_command(self, params: dict[str, Any]) -> list[str]:
        command = ["scripts/query_brightest_stars.py", "--num-stars", str(self.setting(params, "num_stars"))]
        for name, option in (("magnitude_min", "--magnitude-min"), ("magnitude_limit", "--magnitude-limit"),
                             ("snr_min", "--snr-min")):
            if not is_blank(params.get(name)):
                command += [option, f"{float(params[name]):g}"]
        return command


class EuclidVerifyPhotometryStep(FASRCPipelineStep):
    task_params = (
        TaskParam("n", "int", 40, "Stars checked.", min=1),
        TaskParam("size", "int", 256, "Cutout side (VIS pixels).", min=16),
    )

    def __init__(self):
        super().__init__(
            step_id="euclid_verify_photometry",
            label="Verify photometry scale",
            job_name="verify-photometry",
            defaults=StepResources(
                partition="shared", n_cpus=1, n_gpus=0,
                memory="8G", time_limit="30:00",
            ),
            needs_gpu=False,
        )

    def build_command(self, params: dict[str, Any]) -> list[str]:
        return ["scripts/verify_star_photometry.py",
                "--n", str(self.setting(params, "n")), "--size", str(self.setting(params, "size"))]


class EuclidCutoutDownloadStep(FASRCPipelineStep):
    # ``vis_pixels`` comes from /config (job_config.FASRC_STEP_PARAMS).
    task_params = (
        TaskParam("workers", "int", 8, "Parallel download workers.", min=1),
    )

    def __init__(self):
        super().__init__(
            step_id="download_euclid_cutouts",
            label="Download Euclid star cutouts (all bands)",
            job_name="star-cutouts",
            defaults=StepResources(
                partition="shared", n_cpus=8, n_gpus=0,
                memory="16G", time_limit="2:00:00",
            ),
            needs_gpu=False,
        )

    def build_command(self, params: dict[str, Any]) -> list[str]:
        return [
            "scripts/download_all_bands.py",
            "--vis-pixels", str(int(params.get("vis_pixels", 512))),
            "--workers",    str(self.setting(params, "workers")),
        ]


class EuclidPSFExtractStep(FASRCPipelineStep):
    # ``vis_pixels`` / ``output_size`` come from /config; workers = CPUs.
    task_params = (
        TaskParam("stars_per_psf", "int", PSF_STARS_PER_CLUSTER,
                  "Target stars per spatial ePSF cluster.", min=1),
        TaskParam("min_stars_per_psf", "int", PSF_MIN_STARS_PER_CLUSTER,
                  "Smaller clusters merge into a neighbor.", min=1),
        TaskParam("num_stars", "int", 0,
                  "Cap on stars considered per band (0 = every good cutout).",
                  min=0),
        TaskParam("recipe", "choice", LEGACY,
                  "'corrected' smooths NISP, subtracts a local sky and masks neighbors.",
                  choices=tuple(EXTRACTION_RECIPES)),
        TaskParam("output_dir", "str", None,
                  "Folder of the kernels (blank = the one in use). Required with 'corrected'."),
    )

    def __init__(self):
        super().__init__(
            step_id="extract_euclid_psf",
            label="Extract Euclid ePSFs (all 4 bands)",
            job_name="euclid-psf",
            defaults=StepResources(
                partition="shared", n_cpus=8, n_gpus=0,
                # Validation retains paths only. Peak star memory is one
                # ~400-star cluster per CPU worker while its ePSF is built.
                # Scale memory with the CPU count and cutout size.
                memory="48G", time_limit="6:00:00",
            ),
            needs_gpu=False,
        )

    def fill_task_params(self, form: Mapping[str, Any]) -> dict[str, Any]:
        params = super().fill_task_params(form)
        recipe = self.setting(params, "recipe")
        if recipe != LEGACY:
            _require_own_folder(params, f"the recipe {recipe!r}")
        return params

    def build_command(self, params: dict[str, Any]) -> list[str]:
        command = [
            "scripts/extract_all_band_psfs.py",
            "--vis-pixels",        str(int(params.get("vis_pixels", 512))),
            "--stars-per-psf",     str(self.setting(params, "stars_per_psf")),
            "--min-stars-per-psf", str(self.setting(params, "min_stars_per_psf")),
            "--max-procs",         str(self.cpus(params)),
        ]
        num_stars = self.setting(params, "num_stars")
        if num_stars > 0:
            command += ["--num-stars", str(num_stars)]
        # Without it the side is that of the cutout times the oversampling, plus one pixel.
        output_size = int(params.get("output_size", 0) or 0)
        if output_size > 0:
            command += ["--output-size", str(output_size)]
        command += given_options(params, {"output_dir": "--psf-dir"})
        recipe = self.setting(params, "recipe")
        if recipe != LEGACY:
            command += ["--recipe", recipe]
        return command


class PSFRotationPoolStep(FASRCPipelineStep):
    """Precompute the pre-rotated PSF kernel pools (one job, all 4 bands).

    Shells out to ``scripts/pregenerate_psf_rotations.py``: for every cluster
    ePSF, K random telescope-roll rotations (one shared angle table across
    bands, so a pool index is one physical pointing in all four channels) are
    precomputed and streamed to ``euclid_psf_rotpool_<BAND>.fits`` next to
    the source ePSFs. Amortises the ~92 ms/kernel order-3 rotation to a
    one-time build; the pools feed roll augmentation in generation and the
    per-member PSF bagging of on-the-fly training. Re-run after every ePSF
    re-extraction (the pool is a derivative of the cluster kernels).
    """

    task_params = (
        TaskParam("rotations", "int", 12, "Random roll angles per cluster ePSF.",
                  min=1),
        TaskParam("seed", "int", None, "Angle-table seed (blank = random).",
                  prefill=False),
        TaskParam("crop", "int", 0, "Crop kernels to this side (0 = full).", min=0),
        TaskParam("wings", "choice", AS_MEASURED,
                  "'halo_matched' subtracts the flat pedestal of the star cutouts.",
                  choices=PSF_WINGS),
        TaskParam("keep_negative_pixels", "bool", False,
                  "Do not clip negative pixels when a kernel is rolled."),
        TaskParam("psf_dir", "str", None, "Folder of the kernels (blank = the one in use)."),
        TaskParam("output_dir", "str", None,
                  "Folder of the pools (blank = that of the kernels). Required with other wings or kept "
                  "negative pixels."),
    )

    def __init__(self):
        super().__init__(
            step_id="psf_rotation_pool",
            label="Pre-rotate ePSF kernel pools (all 4 bands)",
            job_name="psf-rotpool",
            defaults=StepResources(
                partition="shared", n_cpus=16, n_gpus=0,
                # Rotation workers each hold one 511² kernel; the writer
                # batches one cluster (K+1 kernels) at a time. The source
                # sets (~1.5 GB for 4×356 kernels) dominate.
                memory="16G", time_limit="2:00:00",
            ),
            needs_gpu=False,
        )

    def fill_task_params(self, form: Mapping[str, Any]) -> dict[str, Any]:
        params = super().fill_task_params(form)
        wings = self.setting(params, "wings")
        if wings != AS_MEASURED:
            _require_own_folder(params, f"the wings {wings!r}")
        if self.setting(params, "keep_negative_pixels"):
            _require_own_folder(params, "kept negative pixels")
        return params

    def build_command(self, params: dict[str, Any]) -> list[str]:
        command = [
            "scripts/pregenerate_psf_rotations.py",
            "--rotations", str(self.setting(params, "rotations")),
            "--workers", str(self.cpus(params)),
        ]
        seed = self.setting(params, "seed")
        if seed is not None:
            command += ["--seed", str(seed)]
        crop = self.setting(params, "crop")
        if crop > 0:
            command += ["--crop", str(crop)]
        command += given_options(params, {"psf_dir": "--psf-dir", "output_dir": "--out-dir"})
        wings = self.setting(params, "wings")
        if wings != AS_MEASURED:
            command += ["--wings", wings]
        if self.setting(params, "keep_negative_pixels"):
            command.append("--keep-negative-pixels")
        return command
