"""Steps that read the Euclid archive and make the PSFs."""

from __future__ import annotations

import contextlib
from typing import Any

from euclid_polish.config import Config
from euclid_polish.web.steps.base import FASRCPipelineStep
from euclid_polish.web.steps.resources import (
    StepResources,
)
from euclid_polish.web.steps.task_params import TaskParam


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
                  "Star catalogue defining the support (blank = default)."),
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
        cmd = [
            "scripts/fasrc_download_euclid_sky_cutouts.py",
            "--sampling-mode", "star-support",
            "--n-clusters", str(int(params.get("n_clusters", 44) or 44)),
            "--samples-per-cluster", str(int(
                params.get("samples_per_cluster", 1) or 1
            )),
            "--vis-pixels", str(int(params.get("vis_pixels", 2560) or 2560)),
            "--workers", str(max(1, int(
                params.get("workers", 1) or 1
            ))),
            "--seed", str(int(params.get("seed", 42) or 42)),
            "--source-release", str(
                params.get("source_release", "Q1_R1") or "Q1_R1"
            ),
        ]
        for key, flag in (
            ("star_support_csv", "--star-support-csv"),
            ("sampling_manifest", "--sampling-manifest"),
            ("output_dir", "--output-dir"),
        ):
            value = str(params.get(key, "") or "").strip()
            if value:
                cmd += [flag, value]
        if str(params.get("regenerate_catalog", "")).strip().lower() in (
            "1", "true", "yes", "on",
        ):
            cmd.append("--regenerate-catalog")
        return cmd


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
        cmd = [
            "scripts/fasrc_download_euclid_sky_cutouts.py",
            "--sampling-mode", "archive-fields",
            "--vis-pixels", "256",
            "--workers", str(max(1, int(params.get("workers", 1) or 1))),
            "--source-release", str(
                params.get("source_release", "Q1_R1") or "Q1_R1"
            ),
        ]
        for key, flag in (
            ("source_sampling_manifest", "--source-sampling-manifest"),
            ("sampling_manifest", "--sampling-manifest"),
            ("output_dir", "--output-dir"),
        ):
            value = str(params.get(key, "") or "").strip()
            if value:
                cmd += [flag, value]
        if str(params.get("regenerate_catalog", "")).strip().lower() in (
            "1", "true", "yes", "on",
        ):
            cmd.append("--regenerate-catalog")
        if str(params.get("force_redownload", "")).strip().lower() in (
            "1", "true", "yes", "on",
        ):
            cmd.append("--force-redownload")
        return cmd


#: Brightest-N of the last real catalogue run — the schema default AND the
#: ``build_command`` fallback (the old 200 silently overwrote the catalogue).
EUCLID_QUERY_NUM_STARS = 10_000


class EuclidQueryStep(FASRCPipelineStep):
    # Defaults are the last real catalogue run (10,000 stars, 18 ≤ VIS ≤ 19,
    # S/N ≥ 50). A blank cut means "no cut"; a blank count is the default.
    task_params = (
        TaskParam("num_stars", "int", EUCLID_QUERY_NUM_STARS,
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
        num_stars = int(str(params.get("num_stars") or "").strip()
                        or EUCLID_QUERY_NUM_STARS)
        cmd = ["scripts/query_brightest_stars.py", "--num-stars", str(num_stars)]
        mag_min = str(params.get("magnitude_min", "")).strip()
        if mag_min:
            cmd += ["--magnitude-min", f"{float(mag_min):g}"]
        mag_lim = str(params.get("magnitude_limit", "")).strip()
        if mag_lim:
            cmd += ["--magnitude-limit", f"{float(mag_lim):g}"]
        snr_min = str(params.get("snr_min", "")).strip()
        if snr_min:
            cmd += ["--snr-min", f"{float(snr_min):g}"]
        return cmd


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
        n    = int(params.get("n", 40) or 40)
        size = int(params.get("size", 256) or 256)
        return ["scripts/verify_star_photometry.py",
                "--n", str(n), "--size", str(size)]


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
        vis_pixels = int(params.get("vis_pixels", 512))
        workers    = int(str(params.get("workers") or "").strip() or 8)
        return [
            "scripts/download_all_bands.py",
            "--vis-pixels", str(vis_pixels),
            "--workers",    str(workers),
        ]


class EuclidPSFExtractStep(FASRCPipelineStep):
    # ``vis_pixels`` / ``output_size`` come from /config; workers = CPUs.
    task_params = (
        TaskParam("stars_per_psf", "int", Config.PSF_STARS_PER_CLUSTER,
                  "Target stars per spatial ePSF cluster.", min=1),
        TaskParam("min_stars_per_psf", "int", Config.PSF_MIN_STARS_PER_CLUSTER,
                  "Smaller clusters merge into a neighbour.", min=1),
        TaskParam("num_stars", "int", 0,
                  "Cap on stars considered per band (0 = every good cutout).",
                  min=0),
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

    def build_command(self, params: dict[str, Any]) -> list[str]:
        vis_pixels    = int(params.get("vis_pixels", 512))
        stars_per_psf = int(str(params.get("stars_per_psf") or "").strip()
                            or Config.PSF_STARS_PER_CLUSTER)
        # Minimum cluster size: clusters smaller than this are merged into a
        # neighbour, so no ePSF is built from fewer than ``min_stars`` stars.
        min_stars = int(params.get(
            "min_stars_per_psf", Config.PSF_MIN_STARS_PER_CLUSTER,
        ) or Config.PSF_MIN_STARS_PER_CLUSTER)
        # Use every allocated CPU to build cluster PSFs in parallel.
        n_cpus = int(params.get("n_cpus", 8) or 8)
        cmd = [
            "scripts/extract_all_band_psfs.py",
            "--vis-pixels",        str(vis_pixels),
            "--stars-per-psf",     str(stars_per_psf),
            "--min-stars-per-psf", str(min_stars),
            "--max-procs",         str(n_cpus),
        ]
        # Optional cap on total stars considered per band (blank/0 → all good
        # cutouts, then clustered into groups of stars_per_psf).
        num_stars = int(params.get("num_stars", 0) or 0)
        if num_stars > 0:
            cmd += ["--num-stars", str(num_stars)]
        # Optional explicit final ePSF size (oversampled px); 0/blank →
        # photutils' default (cutout_size × oversampling + 1).
        output_size = int(params.get("output_size", 0) or 0)
        if output_size > 0:
            cmd += ["--output-size", str(output_size)]
        return cmd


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

    def build_command(self, params: dict[str, Any]) -> list[str]:
        rotations = int(params.get("rotations", 12) or 12)
        cmd = [
            "scripts/pregenerate_psf_rotations.py",
            "--rotations", str(rotations),
            # Rotate on every allocated CPU.
            "--workers", str(int(params.get("n_cpus", 16) or 16)),
        ]
        seed = str(params.get("seed", "")).strip()
        if seed:
            with contextlib.suppress(ValueError):
                cmd += ["--seed", str(int(seed))]
        crop = int(params.get("crop", 0) or 0)
        if crop > 0:
            cmd += ["--crop", str(crop)]
        return cmd
