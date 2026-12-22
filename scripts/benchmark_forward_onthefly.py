#!/usr/bin/env python
"""Benchmark: can the forward model (PSF pick → rotate → convolve → rebin →
noise → artifacts → saturation) run ON THE FLY inside the training input
pipeline instead of being baked into the dirty TFRecords?

Times every stage of :class:`ObservationSimulator` on REAL data (clean_train
records + the extracted band ePSF sets), then projects what feeding a GPU
training step would need. Two candidate designs are measured:

  A. **full-field** — forward-model the whole 510² field per visit, then crop
     (exactly what generation does; one example = one full process() call);
  B. **crop-local** — cut an (crop + 2·pad)² HR patch, convolve with the PSF
     kernel centre-cropped to (2·pad+1)², rebin + noise the crop only. Cheaper
     by ~the area ratio; the pad trades wing accuracy for speed, so the
     truncation error is reported against the VIS read noise.

Written for a FASRC LOGIN node (CPU-only, netscratch I/O): every stage prints
wall-clock AND process CPU time — a big gap between them = contention from
other users, so trust the CPU column for compute stages and treat the read
throughput as a lower bound (worse than a compute node would see).

    python scripts/benchmark_forward_onthefly.py                # real records
    python scripts/benchmark_forward_onthefly.py --synthetic    # no records
    python scripts/benchmark_forward_onthefly.py --n-fields 8 --gpu-step-ms 75
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")   # login node: CPU only

from euclid_polish.config import Config  # noqa: E402
from euclid_polish.forward.recipes import RECIPES  # noqa: E402
from euclid_polish.image import Image  # noqa: E402
from euclid_polish.image.tfio import read_images, tfrecord_path  # noqa: E402
from euclid_polish.instrument import EUCLID  # noqa: E402
from euclid_polish.psf import PSF  # noqa: E402
from euclid_polish.psf.psf_library import load_all_band_psf_sets  # noqa: E402
from euclid_polish.psf.psf_set import PSFSample, PSFSet  # noqa: E402
from euclid_polish.sky.observation.noise import apply_archive_noise  # noqa: E402
from euclid_polish.sky.observation.observation_simulator import (  # noqa: E402
    ObservationSimulator,
    ObservationSimulatorConfig,
)
from euclid_polish.training.data import DEFAULT_HR_CROP_SIZE  # noqa: E402
from euclid_polish.training.forward_onthefly import OnTheFlyForward  # noqa: E402
from euclid_polish.training.settings import ScheduleSettings  # noqa: E402

BANDS = list(EUCLID.band_names)
HR_CROP = int(DEFAULT_HR_CROP_SIZE)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records-dir", default=Config.RECORDS_DIR_V2,
                   help="Dir holding clean_train TFRecords (default: "
                        "Config.RECORDS_DIR_V2, i.e. the FASRC data dir when "
                        "EUCLID_POLISH_DATA_DIR is exported).")
    p.add_argument("--psf-dir", default=Config.EUCLID_PSF_DIR)
    p.add_argument("--n-fields", type=int, default=6,
                   help="Fields to read + benchmark on (median over them).")
    p.add_argument("--repeats", type=int, default=3,
                   help="Repeats per field per stage (median taken).")
    p.add_argument("--gpu-step-ms", type=float, default=75.0,
                   help="Assumed GPU train-step time for one batch — the "
                        "budget the input pipeline must stay under. Read the "
                        "real value off a recent ensemble-train job "
                        "(~1000-step wall time).")
    p.add_argument("--batch-size", type=int, default=ScheduleSettings.batch_size)
    p.add_argument("--pads", default="16,32,64,128",
                   help="Crop-local halo half-widths (HR px) to test; the PSF "
                        "kernel is centre-cropped to (2·pad+1)².")
    p.add_argument("--synthetic", action="store_true",
                   help="Skip the records and use random 510² fields "
                        "(smoke-test mode; read throughput not measured).")
    return p.parse_args(argv)


def _bench(fn: Callable[[], object], repeats: int) -> tuple[float, float]:
    """Median (wall_ms, cpu_ms) of ``fn()`` over ``repeats`` runs."""
    walls, cpus = [], []
    for _ in range(repeats):
        w0, c0 = time.perf_counter(), time.process_time()
        fn()
        walls.append((time.perf_counter() - w0) * 1e3)
        cpus.append((time.process_time() - c0) * 1e3)
    return float(np.median(walls)), float(np.median(cpus))


def _row(label: str, wall: float, cpu: float, note: str = "") -> None:
    print(f"  {label:<38s} {wall:9.1f} ms wall {cpu:9.1f} ms cpu  {note}")


def _crop_kernel(psf: PSF, pad: int) -> PSF:
    """Centre-crop a kernel to (2·pad+1)² (or return it unchanged if smaller)."""
    k = np.asarray(psf.data, np.float32)
    side = 2 * int(pad) + 1
    if k.shape[0] <= side:
        return psf
    c = k.shape[0] // 2
    lo, hi = c - pad, c + pad + 1
    return replace(psf, data=k[lo:hi, lo:hi].copy(), fwhm_arcsec=None, stamp=None)


@dataclass(frozen=True)
class GpuBudget:
    """The GPU step that the input pipeline must keep up with."""

    batch: int
    step_ms: float

    def need(self, cpu_ms_per_example: float) -> tuple[float, float]:
        """``(CPU seconds per batch, CPU workers needed)`` for the cost of one example."""
        per_batch_ms = cpu_ms_per_example * self.batch
        return per_batch_ms / 1e3, per_batch_ms / self.step_ms


def synthetic_fields(count: int) -> list[Image]:
    rng = np.random.default_rng(0)
    fields = [Image(data=np.abs(rng.normal(10, 5, (510, 510, 4))).astype(np.float32),
                    pixel_scale_arcsec=Config.DEFAULT_PIXEL_SCALE,
                    band_names=Config.LR_INPUT_BAND_NAMES,
                    is_clean=True, index=i)
              for i in range(count)]
    print(f"synthetic fields: {len(fields)} × {fields[0].data.shape}\n")
    return fields


def read_fields(records_dir: str, count: int) -> list[Image]:
    """Read and time the first clean training fields; an empty list after a message when there are none."""
    clean_path = tfrecord_path(records_dir, "clean_train")
    if not os.path.exists(clean_path):
        print(f"✗ no clean_train records at {clean_path} — pass "
              "--records-dir or use --synthetic")
        return []
    start = time.perf_counter()
    fields = read_images(clean_path, num_images=count)
    read_s = time.perf_counter() - start
    mb = sum(f.data.nbytes for f in fields) / 1e6
    print(f"data read: {len(fields)} fields ({mb:.0f} MB) in {read_s:.2f} s"
          f" → {len(fields) / read_s:.1f} fields/s, {mb / read_s:.0f} MB/s"
          f"  [{clean_path}]")
    if not fields:
        print("✗ zero records read")
        return []
    print(f"field shape: {fields[0].data.shape} @ "
          f"{fields[0].pixel_scale_arcsec}\"/pix\n")
    return fields


def load_psf_sets(psf_dir: str) -> dict[str, PSFSet]:
    start = time.perf_counter()
    psf_sets = load_all_band_psf_sets(psf_dir=psf_dir, target_pixel_scale=Config.DEFAULT_PIXEL_SCALE)
    print(f"PSF sets loaded in {time.perf_counter() - start:.2f} s (one-time):")
    for name in BANDS:
        ps = psf_sets[name]
        print(f"  {name}: {ps.n} kernel(s) {ps.shape} @ {ps.pixel_scale}\"/pix")
    print()
    return psf_sets


def _add_noise(lr_bands: dict[str, np.ndarray], rng: np.random.Generator, *, artifacts: bool) -> None:
    for name in BANDS:
        apply_archive_noise(lr_bands[name], Config.get_band(name), rng, add_artifacts=artifacts)


def time_stages(hr: np.ndarray, psf_sets: dict[str, PSFSet], simulator: ObservationSimulator,
                rng: np.random.Generator, repeats: int) -> dict[str, PSF]:
    """Time every stage of the simulation on one full field; returns the rotated kernels that it used."""
    print("— per-stage, FULL field (one channel = VIS unless noted) —")
    sample = PSFSample(index=0, angle=137.0)            # force a rotation
    rotated: dict[str, PSF] = {}
    convolved: dict[str, np.ndarray] = {}
    rebinned: dict[str, np.ndarray] = {}

    def rotate() -> None:
        rotated.update({name: psf_sets[name].apply_sample(sample) for name in BANDS})

    def convolve() -> None:
        convolved.update({name: rotated[name].convolved_with(hr[..., k]) for k, name in enumerate(BANDS)})

    def rebin() -> None:
        rebinned.update({name: ObservationSimulator.sum_rebin(convolved[name], 2) for name in BANDS})

    _row("PSF rotate (all 4 bands, order-3)", *_bench(rotate, repeats))
    _row("fftconvolve (all 4 bands, full field)", *_bench(convolve, repeats))
    _row("sum-rebin ×2 (all 4 bands)", *_bench(rebin, repeats))
    _row("MER noise (native NISP + resample, 4 bands)",
         *_bench(lambda: _add_noise(rebinned, rng, artifacts=False), repeats))
    _row("MER noise + artifacts (4 bands)",
         *_bench(lambda: _add_noise(rebinned, rng, artifacts=True), repeats))
    lr_stack = np.stack([rebinned[n] for n in BANDS], axis=-1).astype(np.float32)
    # The noise-free stack is both the dirty image and the trigger here.
    _row("saturation masking (stack)",
         *_bench(lambda: simulator.apply_saturation(lr_stack.copy(), lr_stack, rng), repeats))
    return rotated


def time_full_fields(fields: list[Image], simulator: ObservationSimulator, rng: np.random.Generator,
                     budget: GpuBudget) -> None:
    """Design A: simulate a whole field for every training example."""
    times = [_bench(lambda f=f: simulator.process(f, rng), 1) for f in fields]
    wall, cpu = (float(np.median(column)) for column in zip(*times, strict=True))
    _row("FULL process() (4 bands, e2e)", wall, cpu,
         f"(median over {len(fields)} fields)")
    print()
    print("— design A: full-field forward per training example —")
    batch_s, workers = budget.need(cpu)
    print(f"  {cpu:.0f} ms cpu/example → {batch_s:.1f} s/batch({budget.batch})"
          f" → needs ~{workers:.0f} parallel CPU workers to hide behind a "
          f"{budget.step_ms:.0f} ms GPU step\n")


def time_crops(fields: list[Image], rotated: dict[str, PSF], pads: list[int], rng: np.random.Generator,
               repeats: int, budget: GpuBudget) -> None:
    """Design B: simulate only a crop and a halo around it, with the kernel cut to the halo.

    The cut makes an error that depends on the field, since the wings of a bright star dominate it. It is
    measured against the whole kernel on every field, and printed next to the VIS read noise.
    """
    print("— design B: crop-local forward (HR crop + pad halo, truncated "
          "kernel) —")
    read_noise = float(Config.get_band("VIS").read_noise_e)
    hr = np.asarray(fields[0].data, np.float32)
    start = (hr.shape[0] - HR_CROP) // 2 // 2 * 2       # block-aligned centre crop
    vis = [np.asarray(f.data, np.float32)[..., 0] for f in fields]
    references = [rotated["VIS"].convolved_with(image)[start: start + HR_CROP, start: start + HR_CROP]
                  for image in vis]
    print(f"  {'pad':>4s} {'kernel':>8s} {'flux kept':>9s} "
          f"{'ms/example(cpu)':>16s} {'s/batch':>8s} {'workers':>8s}   "
          f"trunc RMS med/worst e⁻ (RN {read_noise:.1f})")
    for pad in pads:
        halo = slice(start - pad, start + HR_CROP + pad)
        patch = hr[halo, halo, :]
        if patch.shape[0] != HR_CROP + 2 * pad:
            print(f"  {pad:>4d}  (field too small for this pad — skipped)")
            continue
        kernels = {name: _crop_kernel(rotated[name], pad) for name in BANDS}
        core = slice(pad, pad + HR_CROP)

        def one_example(kernels=kernels, patch=patch, core=core) -> None:
            _add_noise({name: ObservationSimulator.sum_rebin(
                kernels[name].convolved_with(patch[..., k])[core, core], 2)
                for k, name in enumerate(BANDS)}, rng, artifacts=True)

        _wall, cpu = _bench(one_example, repeats)
        errors = [float(np.sqrt(np.mean(
            (kernels["VIS"].convolved_with(image[halo, halo])[core, core] - reference) ** 2)))
            for image, reference in zip(vis, references, strict=True)]
        flux_kept = float(np.asarray(kernels["VIS"].data, np.float64).sum()
                          / np.asarray(rotated["VIS"].data, np.float64).sum())
        median, worst = float(np.median(errors)), float(np.max(errors))
        batch_s, workers = budget.need(cpu)
        print(f"  {pad:>4d} {2 * pad + 1:>7d}² {flux_kept:>8.4f} "
              f"{cpu:>13.1f} ms {batch_s:>7.2f} s {workers:>8.1f}   "
              f"{median:.3f} / {worst:.3f} e⁻ "
              f"({median / read_noise * 100:.0f}% / {worst / read_noise * 100:.0f}% RN)")
    print()


def time_threads(field: Image, psf_sets: dict[str, PSFSet], ncpu: int) -> None:
    """Design C: throughput of the simulation that training uses, against the number of threads.

    tf.data runs the simulation in threads, so its ceiling is set by how much of it releases the GIL: FFT
    convolution mostly does, numpy random sampling mostly does not.
    """
    print("— design C: OnTheFlyForward thread scaling (K=16 crops/field) —")
    forward = OnTheFlyForward(psf_sets, seed=0, crops_per_field=16, inject_stars=False)
    hr = np.asarray(field.data, np.float32)
    forward.crops(hr)                                    # warm-up / traces
    base_rate = None
    print(f"  {'threads':>8s} {'fields/s':>9s} {'ex/s (K=16)':>12s} "
          f"{'speedup':>8s} {'ms/batch(16)':>13s}")
    for nthreads in (1, 2, 4, 8, 16):
        if nthreads > ncpu:
            break
        n_jobs = max(2 * nthreads, 6)
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=nthreads) as ex:
            list(ex.map(lambda _i: forward.crops(hr), range(n_jobs)))
        rate = n_jobs / (time.perf_counter() - start)
        base_rate = base_rate or rate
        ex_s = rate * 16
        print(f"  {nthreads:>8d} {rate:>9.2f} {ex_s:>12.0f} "
              f"{rate / base_rate:>7.1f}x {16_000 / ex_s:>10.0f} ms")
    print("  (speedup plateaus where the GIL-bound stages — numpy random "
          "noise, python glue — saturate; allocate CPUs up to ~the plateau, "
          "then raise crops/field instead)\n")


NOTES = """\
— notes —
  · flux kept < 1 and trunc RMS are the PHYSICS cost of the pad: \
wing flux the truncated kernel redistributes. Safe when RMS ≪ read noise.
  · rotation can be amortised: pre-rotate a pool of kernels per \
epoch (e.g. 64 rolls × clusters) and draw from it — the rotate row \
above then drops out of the per-example cost.
  · workers = CPU processes needed to hide the forward step behind \
the GPU step; the training nodes currently allocate 4 CPUs \
(~2 effective under contention).
  · a GPU-side variant (batched tf.nn.conv2d / FFT inside the \
input-consuming train step) pays ~0 CPU; this script bounds the \
CPU designs only."""


def main() -> int:
    args = parse_args()
    pads = [int(x) for x in args.pads.split(",") if x.strip()]
    ncpu = os.cpu_count() or 1
    print("=== on-the-fly forward-model benchmark ===")
    print(f"host CPUs: {ncpu} · batch {args.batch_size} · HR crop {HR_CROP}px "
          f"· GPU step budget {args.gpu_step_ms:.0f} ms/batch")
    print("(login node: wall ≫ cpu on a stage ⇒ contention; trust the cpu "
          "column for compute, read throughput is a lower bound)\n")

    fields = (synthetic_fields(args.n_fields) if args.synthetic
              else read_fields(args.records_dir, args.n_fields))
    if not fields:
        return 2
    psf_sets = load_psf_sets(args.psf_dir)
    simulator = ObservationSimulator(
        psf_sets_by_band=psf_sets,
        config=ObservationSimulatorConfig(
            add_noise=True, add_artifacts=True, add_saturation=True,
            # Time the training operator: per-source blackout draws.
            saturation_mask_prob=RECIPES["training"]["saturation_mask_prob"],
        ))
    rng = np.random.default_rng(1)
    budget = GpuBudget(int(args.batch_size), args.gpu_step_ms)
    rotated = time_stages(np.asarray(fields[0].data, np.float32), psf_sets, simulator, rng, args.repeats)
    time_full_fields(fields, simulator, rng, budget)
    time_crops(fields, rotated, pads, rng, args.repeats, budget)
    time_threads(fields[0], psf_sets, ncpu)
    print(NOTES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
