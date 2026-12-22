"""Check the batched paths of the grid detector and of the training penalty.

    python -m euclid_polish_lab.eval.battery.grid_selfcheck [--image SR.npy] [--device /GPU:0]

In battery runs made on the cluster, :meth:`AxisExcess.zscore` of a whole image
(windows and FFT on a rank-6 tensor) was right for the first 16 windows of the
flattened batch only, while :meth:`AxisExcess.statistics` of the same windows
stacked beforehand (rank 4) was right. The stored values are reproduced to 5e-7
by a correct power spectrum whose ring contraction (``tf.einsum`` in
:meth:`AxisExcess.ring_power`) reads row ``k`` of the flattened ``(N, w²)``
power from element ``(k % 16) w² + (k // 16) 16``: the FFT is not at fault. Why
that build of TensorFlow does so is not known. This runs both paths, their parts
(the two kinds of contraction by themselves), and
the training penalty (:mod:`euclid_polish.training.isotropy`) on one image, on
every device TensorFlow sees, against NumPy or against the same call made one
window at a time. It reads nothing but ``--image`` and writes nothing. Exit
code 1 when a stage is wrong.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Sequence

import numpy as np
import tensorflow as tf

from euclid_polish.training.isotropy import MultiScaleIsotropy, ResidualIsotropy
from euclid_polish_lab.training.grid_penalty import AxisExcess, default_detector

#: Side of a real tile's SR image with the battery's border of 32 px dropped.
SIDE = 446
BANDS = 4
#: Batch of training crops the penalty is checked on.
CROPS, CROP_SIDE = 4, 192
TOLERANCE = 1e-3


def sample_image(seed: int = 0) -> np.ndarray:
    """White noise with a faint grid along the rows, ``(1, SIDE, SIDE, BANDS)``."""
    noise = np.random.default_rng(seed).normal(size=(1, SIDE, SIDE, BANDS)).astype(np.float32)
    return noise + 0.2 * np.cos(2 * np.pi * np.arange(SIDE, dtype=np.float32) / 8)[None, :, None, None]


def compare(got: np.ndarray, want: np.ndarray, entry_ndim: int) -> str:
    """``"ok"``, or where ``got`` first leaves ``want``; the last ``entry_ndim``
    axes are one entry and the axes before them are the flattened batch."""
    size = int(np.prod(want.shape[want.ndim - entry_ndim:])) if entry_ndim else 1
    g, w = np.asarray(got).reshape(-1, size), np.asarray(want).reshape(-1, size)
    scale = np.abs(w).max(axis=1, keepdims=True) + 1e-3 * np.abs(w).max() + 1e-30
    error = (np.abs(g - w) / scale).max(axis=1)
    bad = np.flatnonzero(~(error <= TOLERANCE))
    if not bad.size:
        return "ok"
    worst = np.nanmax(error)
    return f"WRONG: {bad.size} of {len(w)} entries, first at {bad[0]} of {len(w)}, worst {worst:.3g}"


def _power(spectrum) -> np.ndarray:
    return np.abs(np.asarray(spectrum)) ** 2


def product_stages(window: int = 64, rings: int = 19) -> Iterator[tuple[str, str]]:
    """``(stage, verdict)`` of the two contractions of the power spectra, on
    random numbers, against NumPy."""
    rng = np.random.default_rng(1)
    power = rng.random((1, 7, 7, BANDS, window, window)).astype(np.float32)
    masks = (rng.random((rings, window, window)) < 0.1).astype(np.float32)
    got = tf.einsum("...ij,rij->...r", tf.constant(power), tf.constant(masks)).numpy()
    want = np.einsum("...ij,rij->...r", power, masks, optimize=True)
    yield "einsum ...ij,rij->...r (grid detector)", compare(got, want, 1)
    flat = power.reshape(-1, BANDS, window * window)
    rows = masks.reshape(rings, -1)
    got = tf.einsum("ncp,rp->ncr", tf.constant(flat), tf.constant(rows)).numpy()
    yield "einsum ncp,rp->ncr (training penalty)", compare(got, np.einsum("ncp,rp->ncr", flat, rows,
                                                                          optimize=True), 1)


def detector_stages(det: AxisExcess, image: np.ndarray) -> Iterator[tuple[str, str]]:
    """``(stage, verdict)`` of the model battery's detector."""
    w = det.window
    n = image.shape[1] // w
    hp = det.highpass(tf.constant(image)).numpy()
    windows = np.stack([np.stack([np.moveaxis(hp[0, i * w:(i + 1) * w, k * w:(k + 1) * w], -1, 0)
                                  for k in range(n)]) for i in range(n)])[None]          # (1, n, n, C, w, w)
    yield "windows, rank 6 transpose", compare(det.windows(tf.constant(hp)).numpy(), windows, 2)
    wanted = _power(np.fft.fft2(windows.astype(np.float64)))
    complex_windows = tf.complex(tf.constant(windows), tf.zeros(windows.shape))
    yield "fft2d, rank 6", compare(_power(tf.signal.fft2d(complex_windows)), wanted, 2)
    rank4 = tf.reshape(complex_windows, (n * n, BANDS, w, w))
    yield "fft2d, rank 4", compare(_power(tf.signal.fft2d(rank4)), wanted.reshape(n * n, BANDS, w, w), 2)

    stacked = windows.reshape(n * n, BANDS, w, w)
    single = [det.statistics(tf.constant(stacked[i:i + 1])) for i in range(n * n)]
    z = np.concatenate([s["z"] for s in single])                                        # (n², C)
    yield "statistics of stacked windows", compare(det.statistics(tf.constant(stacked))["z"], z, 0)
    yield "zscore of a whole image", compare(det.zscore(tf.constant(image)).numpy().reshape(n * n, BANDS),
                                             z, 0)
    on, predicted = det.ring_power(tf.constant(windows))
    each = [det.ring_power(tf.constant(stacked[i:i + 1])) for i in range(n * n)]
    for name, got, index in (("on-axis ring sums, rank 6", on, 0), ("predicted ring sums, rank 6",
                                                                    predicted, 1)):
        want = np.concatenate([pair[index].numpy() for pair in each])
        yield name, compare(got.numpy().reshape(want.shape), want, 1)


def _spectra_and_gradient(scale: ResidualIsotropy, residual: np.ndarray,
                          apply: Callable) -> tuple[np.ndarray, np.ndarray]:
    x = tf.constant(residual)
    with tf.GradientTape() as tape:
        tape.watch(x)
        spectra = apply(x)
        total = tf.reduce_sum(spectra * tf.range(scale.n_bins, dtype=tf.float32))
    return spectra.numpy(), tf.convert_to_tensor(tape.gradient(total, x)).numpy()


def penalty_stages(image: np.ndarray, *, compiled: bool) -> Iterator[tuple[str, str]]:
    """``(stage, verdict)`` of the training penalty: the spectra of a batch and
    their gradient against the same, one window at a time."""
    crops = np.stack([image[0, i:i + CROP_SIDE, i:i + CROP_SIDE] for i in range(CROPS)]).astype(np.float32)
    for scale in MultiScaleIsotropy().scales:
        w = scale.window
        n = CROP_SIDE // w
        residual = crops[:, :n * w, :n * w]
        apply = scale.normalized_spectra
        if compiled:
            apply = tf.function(apply, jit_compile=True)
        got, gradient = _spectra_and_gradient(scale, residual, apply)
        want, want_gradient = [], np.zeros_like(residual)
        for b in range(CROPS):
            for i in range(n):
                for k in range(n):
                    cut = (slice(b, b + 1), slice(i * w, (i + 1) * w), slice(k * w, (k + 1) * w))
                    one, grad = _spectra_and_gradient(scale, residual[cut], scale.normalized_spectra)
                    want.append(one)
                    want_gradient[cut] = grad
        how = "compiled, " if compiled else ""
        label = f"{w} px {scale.period_min:g}-{scale.period_max:g}"
        yield f"training isotropy {how}{label} spectra", compare(got, np.concatenate(want), 1)
        yield f"training isotropy {how}{label} gradient", compare(gradient, want_gradient, 3)


def check(image: np.ndarray, device: str, say: Callable[[str], None]) -> int:
    """Run every stage on ``device``; the number of wrong ones."""
    say(f"{device}:")
    wrong = 0
    with tf.device(device):
        for stages in (product_stages(), detector_stages(default_detector(), image), penalty_stages(image, compiled=False),
                       penalty_stages(image, compiled=True)):
            for name, verdict in stages:
                say(f"  {name:<44} {verdict}")
                wrong += verdict != "ok"
    return wrong


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", help="an (H, W, 4) .npy image in electrons instead of the built-in one")
    p.add_argument("--device", action="append", help="TensorFlow device (default: every CPU and GPU)")
    args = p.parse_args(argv)
    if args.image:
        image = np.nan_to_num(np.load(args.image)).astype(np.float32)[None, :SIDE, :SIDE]
        if image.shape != (1, SIDE, SIDE, BANDS):
            p.error(f"--image needs at least ({SIDE}, {SIDE}, {BANDS}) pixels")
    else:
        image = sample_image()
    gpus = [f"/GPU:{i}" for i in range(len(tf.config.list_physical_devices("GPU")))]
    print(f"TensorFlow {tf.__version__}, GPUs {len(gpus)}")
    wrong = sum(check(image, device, print) for device in args.device or ["/CPU:0", *gpus])
    print("all stages agree" if not wrong else f"{wrong} stage(s) wrong")
    return int(wrong > 0)


if __name__ == "__main__":
    raise SystemExit(main())
