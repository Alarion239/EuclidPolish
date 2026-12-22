"""Classical baselines for the test table, scored exactly like a network.

* **empty** — no light at all;
* **interpolation** — the input, cubic ×2 (the battery's ``lr_up``);
* **Wiener** — the linear estimate with the known PSF, a scene power spectrum
  taken from validation truths and one noise weight ``β`` per band;
* **Richardson-Lucy** — the multiplicative iteration with the known PSF, the
  noise variance as a background term, stopped after a number of iterations.

The known PSF is the mean ePSF of each band: what a user of the data has, not
the one cluster a simulated field was made with. The model is that of the
forward simulation: the HR scene convolved with the kernel, then 2 × 2 HR
pixels summed. Both deconvolutions are blurred to the target PSF, as the truth
is. Their free numbers are chosen on **validation** fields by the test's own
metric, never on the test.

    python -m euclid_polish_lab.eval.baselines --records DIR --test-records DIR --out DIR
"""
from __future__ import annotations

import argparse
import os
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np
from scipy.ndimage import distance_transform_edt

from euclid_polish.config import Config
from euclid_polish.image import Image
from euclid_polish.image.collection import ImageSet
from euclid_polish.image.tfio import tfrecord_path
from euclid_polish.instrument import EUCLID
from euclid_polish.io.npz import write_npz
from euclid_polish.psf.psf_library import load_all_band_psf_sets
from euclid_polish.settings import ContextThreadPool
from euclid_polish.training.target_blur import blur_target_array
from euclid_polish_lab.eval.battery.common import write_json
from euclid_polish_lab.eval.battery.grid import lr_up, noise_sigma
from euclid_polish_lab.eval.knee_psnr import integrated_psnr, knee_psnr
from euclid_polish_lab.eval.stored_models import scoring

#: LR pixels mirrored onto each side before the transforms.
PAD = 32
#: Side (HR pixels) the mean ePSF is cropped to.
KERNEL_SIDE = 151
#: Richardson-Lucy leaves at 0 the HR pixels that the data hardly see.
MIN_SENSITIVITY = 0.2
#: Fields of one band: ``(index, LR (H, W, C), HR record)``.
Field = tuple[int, np.ndarray, Image]


class Model(Protocol):
    def super_resolve(self, lr: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class Grid:
    """The values the tuning tries."""

    wiener_beta: tuple[float, ...] = tuple(10.0 ** e for e in np.arange(-4.0, 2.1, 0.5))
    rl_start: tuple[float, ...] = (1e-5, 1e-4, 1e-3, 1e-2)     # first image, x (noise sigma / 4)
    rl_iterations: tuple[int, ...] = (5, 8, 12, 16, 20, 30, 45, 60, 80, 120, 160)


@dataclass(frozen=True)
class Settings:
    """What the validation fields chose, one value per band."""

    wiener_beta: tuple[float, ...]
    rl_start: tuple[float, ...]
    rl_iterations: tuple[int, ...]
    prior: np.ndarray               # (bands, radial bins): |scene spectrum|², see scene_prior
    target_fwhm: float
    n_fields: int

    def save(self, path: str | os.PathLike[str]) -> None:
        write_npz(path, {k: np.asarray(v) for k, v in asdict(self).items()})

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Settings:
        with np.load(path) as d:
            return cls(tuple(float(v) for v in d["wiener_beta"]), tuple(float(v) for v in d["rl_start"]),
                       tuple(int(v) for v in d["rl_iterations"]), d["prior"], float(d["target_fwhm"]),
                       int(d["n_fields"]))


def mean_kernels(psf_dir: str | None = None) -> list[np.ndarray]:
    """The mean ePSF of each band on the HR grid, unit sum."""
    sets = load_all_band_psf_sets(psf_dir=psf_dir, require_empirical=True)
    out = []
    for band in EUCLID.band_names:
        side = min(KERNEL_SIDE, sets[band].shape[0])
        kernel = np.asarray(sets[band].mean().centre_cropped_to(side).data, np.float64)
        out.append(kernel / kernel.sum())
    return out


# -- the forward model --------------------------------------------------------- #

def _sizes(lr_side: int) -> tuple[int, int]:
    """``(padded LR side, HR transform side)``."""
    padded = lr_side + 2 * PAD + (lr_side % 2)
    return padded, 2 * padded


def transfer(kernel: np.ndarray, size: int) -> np.ndarray:
    """Transform of HR convolution with ``kernel`` followed by the 2 × 2 sum:
    every second sample of its output is an LR pixel."""
    c = kernel.shape[0] // 2
    placed = np.roll(np.pad(kernel, ((0, size - kernel.shape[0]),) * 2), (-c, -c), (0, 1))
    k = np.fft.fftfreq(size)
    pair = 1.0 + np.exp(2j * np.pi * k)
    return np.fft.fft2(placed) * pair[:, None] * pair[None, :]


def _padded(lr: np.ndarray, size: int) -> np.ndarray:
    after = size - lr.shape[0] - PAD
    return np.pad(lr, ((PAD, after), (PAD, after)), mode="symmetric")


def _blank(lr: np.ndarray) -> np.ndarray:
    return ~np.isfinite(lr) | (lr == 0)


def _filled(lr: np.ndarray) -> np.ndarray:
    """Blank pixels take the value of the nearest measured one."""
    bad = _blank(lr)
    if not bad.any() or bad.all():
        return np.where(bad, 0.0, lr)
    index = distance_transform_edt(bad, return_distances=False, return_indices=True)
    return lr[tuple(index)]


def band_sigma(lr: np.ndarray) -> float:
    """The noise of one input band, from the input alone."""
    return noise_sigma(lr[~_blank(lr)])


def _to_target(hr: np.ndarray, side: int, fwhm: float) -> np.ndarray:
    """Blurred to the target PSF and cropped back to ``side`` LR pixels."""
    blurred = blur_target_array(hr, fwhm, pixel_scale_arcsec=EUCLID.hr_scale_arcsec)
    cut = slice(2 * PAD, 2 * PAD + 2 * side)
    return np.asarray(blurred[cut, cut], np.float32)


# -- Wiener -------------------------------------------------------------------- #

def _radial_bins(size: int) -> np.ndarray:
    k = np.fft.fftfreq(size)
    return np.minimum((np.hypot(k[:, None], k[None, :]) * size).astype(int), size // 2)


def scene_prior(truths: Sequence[np.ndarray], size: int) -> np.ndarray:
    """``(bands, size // 2 + 1)``: the radial mean of ``|FFT|²`` of HR truths
    ``(2H, 2W, C)``, the geometric mean over fields."""
    bins = _radial_bins(size)
    counts = np.bincount(bins.ravel())
    spectra = [[np.bincount(bins.ravel(), (np.abs(np.fft.fft2(t[..., b], (size, size))) ** 2).ravel())
                / counts for b in range(t.shape[-1])] for t in truths]
    return np.exp(np.log(np.asarray(spectra) + 1e-30).mean(axis=0))


class _Wiener:
    """One band of one input, ready for any ``β``."""

    def __init__(self, lr: np.ndarray, kernel: np.ndarray, prior: np.ndarray, fwhm: float) -> None:
        padded, size = _sizes(lr.shape[0])
        half = size // 2
        self.side, self.fwhm, self.size = lr.shape[0], fwhm, size
        self.h = transfer(kernel, size)
        self.s = prior[_radial_bins(size)]
        self.y = np.tile(np.fft.fft2(_padded(_filled(lr), padded)), (2, 2))
        seen = (np.abs(self.h) ** 2 * self.s).reshape(2, half, 2, half).sum((0, 2)) / 16.0
        self.signal = np.tile(seen, (2, 2))
        self.noise = padded ** 2 * band_sigma(lr) ** 2

    def solve(self, beta: float) -> np.ndarray:
        x = beta * self.s * np.conj(self.h) / 4.0 * self.y / (beta * self.signal + self.noise)
        return np.clip(_to_target(np.fft.ifft2(x).real, self.side, self.fwhm), 0.0, None)


# -- Richardson-Lucy ----------------------------------------------------------- #

def richardson_lucy(lr: np.ndarray, kernel: np.ndarray, start: float, iterations: Iterable[int],
                    fwhm: float) -> Iterator[tuple[int, np.ndarray]]:
    """``(n, image)`` after each ``n`` of ``iterations``. Blank pixels carry no
    weight; the noise variance is added to the data and to the model, so that
    sky noise below 0 stays a Poisson-like number."""
    wanted = sorted(set(iterations))
    padded, size = _sizes(lr.shape[0])
    h = transfer(kernel, size)[:, :size // 2 + 1]
    blank = _blank(lr)
    at = slice(PAD, PAD + lr.shape[0])
    y, w = np.zeros((padded, padded)), np.zeros((padded, padded))
    y[at, at], w[at, at] = np.where(blank, 0.0, lr), ~blank
    sigma = band_sigma(lr)
    background = sigma ** 2
    data = np.clip(y + background, 0.0, None)

    def forward(x: np.ndarray) -> np.ndarray:
        return np.fft.irfft2(np.fft.rfft2(x) * h, (size, size))[::2, ::2]

    def adjoint(r: np.ndarray) -> np.ndarray:
        spread = np.zeros((size, size))
        spread[::2, ::2] = r
        return np.fft.irfft2(np.fft.rfft2(spread) * np.conj(h), (size, size))

    sensitivity = adjoint(w)
    seen = sensitivity > MIN_SENSITIVITY
    norm = np.maximum(sensitivity, MIN_SENSITIVITY)
    x = np.where(seen, start * sigma / 4.0, 0.0)
    for n in range(1, wanted[-1] + 1):
        ratio = w * data / (np.clip(forward(x), 0.0, None) + background)
        x = np.where(seen, x * np.clip(adjoint(ratio), 0.0, None) / norm, 0.0)
        if n in wanted:
            yield n, _to_target(x, lr.shape[0], fwhm)


# -- the four baselines as models ---------------------------------------------- #

class EmptyImage:
    def super_resolve(self, lr: np.ndarray) -> np.ndarray:
        return np.zeros((2 * lr.shape[0], 2 * lr.shape[1], lr.shape[2]), np.float32)


class Interpolation:
    def super_resolve(self, lr: np.ndarray) -> np.ndarray:
        return lr_up(lr)


@dataclass(frozen=True)
class Wiener:
    kernels: Sequence[np.ndarray]
    settings: Settings

    def super_resolve(self, lr: np.ndarray) -> np.ndarray:
        s = self.settings
        return np.stack([_Wiener(lr[..., b], k, s.prior[b], s.target_fwhm).solve(s.wiener_beta[b])
                         for b, k in enumerate(self.kernels)], axis=-1)


@dataclass(frozen=True)
class RichardsonLucy:
    kernels: Sequence[np.ndarray]
    settings: Settings

    def super_resolve(self, lr: np.ndarray) -> np.ndarray:
        s = self.settings
        out = [next(richardson_lucy(lr[..., b], k, s.rl_start[b], [s.rl_iterations[b]], s.target_fwhm))[1]
               for b, k in enumerate(self.kernels)]
        return np.stack(out, axis=-1)


def make(kernels: Sequence[np.ndarray], settings: Settings) -> dict[str, Model]:
    """The four baselines by name."""
    return {"empty": EmptyImage(), "interpolation": Interpolation(),
            "wiener": Wiener(kernels, settings), "richardson_lucy": RichardsonLucy(kernels, settings)}


# -- tuning and scoring -------------------------------------------------------- #

def _band_score(image: np.ndarray, truth: np.ndarray) -> float:
    return float(integrated_psnr(knee_psnr(image, truth)))


def tune(fields: Sequence[tuple[np.ndarray, Image]], kernels: Sequence[np.ndarray], fwhm: float,
         grid: Grid | None = None, log=lambda message: None) -> Settings:
    """The values of ``grid`` with the best mean ∫PSNR over the validation
    ``fields`` ``(LR, HR record)``, band by band."""
    grid = grid or Grid()
    truths = [scoring.field_truth(record, fwhm) for _lr, record in fields]
    size = _sizes(fields[0][0].shape[0])[1]
    prior = scene_prior([np.asarray(record.data, np.float64) for _lr, record in fields], size)
    betas, starts, iterations = [], [], []
    for b, kernel in enumerate(kernels):
        wiener = np.zeros(len(grid.wiener_beta))
        rl = np.zeros((len(grid.rl_start), len(grid.rl_iterations)))
        for (lr, _record), truth in zip(fields, truths, strict=True):
            solver = _Wiener(lr[..., b], kernel, prior[b], fwhm)
            wiener += [_band_score(solver.solve(beta), truth[..., b]) for beta in grid.wiener_beta]
            for i, start in enumerate(grid.rl_start):
                rl[i] += [_band_score(image, truth[..., b]) for _n, image in
                          richardson_lucy(lr[..., b], kernel, start, grid.rl_iterations, fwhm)]
        i, j = np.unravel_index(int(np.argmax(rl)), rl.shape)
        betas.append(float(grid.wiener_beta[int(np.argmax(wiener))]))
        starts.append(float(grid.rl_start[i]))
        iterations.append(int(sorted(grid.rl_iterations)[j]))
        log(f"  {EUCLID.band_names[b]}: Wiener beta {betas[-1]:.3g}, Richardson-Lucy start "
            f"{starts[-1]:g}, {iterations[-1]} iterations")
    return Settings(tuple(betas), tuple(starts), tuple(iterations), prior, float(fwhm), len(fields))


def score(models: dict[str, Model], fields: Iterable[Field], fwhm: float) -> dict[str, dict]:
    """Each model's ∫PSNR on ``fields``, by the measures that score a network
    (:class:`~euclid_polish_lab.eval.stored_models.scoring.FieldMeasurements`)."""
    with ContextThreadPool(max_workers=scoring.WORKERS) as pool:
        measured = {name: scoring.FieldMeasurements(pool, fwhm) for name in models}
        for index, lr, record in fields:
            for name, model in models.items():
                measured[name].add(index, model.super_resolve(lr), record)
        out = {}
        for name, collected in measured.items():
            curves = collected.curves()
            integrated = integrated_psnr(curves.mean(axis=0))
            out[name] = {"integrated": np.round(integrated, 4).tolist(),
                         "mean": round(float(np.mean(integrated)), 4), "n_fields": len(collected.fields)}
    return out


def validation_fields(records_dir: str, n: int) -> list[tuple[np.ndarray, Image]]:
    """The first ``n`` ``(LR, HR record)`` of the validation split."""
    hr = ImageSet.read(tfrecord_path(records_dir, "hr_validate"), num_images=n)
    lr = ImageSet.read(tfrecord_path(records_dir, "dirty_validate"), num_images=n)
    out = []
    for target, dirty in zip(hr, lr, strict=True):
        if target.index != dirty.index:
            raise ValueError(f"{records_dir}: validation pair {dirty.index} / {target.index} does not match")
        out.append((np.asarray(dirty.data, np.float32), target))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", required=True, help="folder with the validation records (tuning)")
    p.add_argument("--test-records", required=True, help="folder with the test records (scoring)")
    p.add_argument("--out", required=True, help="folder for settings.npz and scores.json")
    p.add_argument("--psf-dir", default=None, help="ePSF folder (default: the configured one)")
    p.add_argument("--tune-fields", type=int, default=8)
    p.add_argument("--test-fields", type=int, default=100)
    p.add_argument("--overwrite", action="store_true", help="replace the results that --out already holds")
    args = p.parse_args(argv)
    settings_path, scores_path = (os.path.join(args.out, name) for name in ("settings.npz", "scores.json"))
    held = [path for path in (settings_path, scores_path) if os.path.lexists(path)]
    if held and not args.overwrite:
        p.error(f"{', '.join(held)} exists; pass --overwrite to replace the results in --out")
    os.makedirs(args.out, exist_ok=True)
    kernels = mean_kernels(args.psf_dir)
    settings = tune(validation_fields(args.records, args.tune_fields), kernels, Config.TARGET_PSF_FWHM_ARCSEC,
                    log=print)
    settings.save(settings_path)
    scores = score(make(kernels, settings),
                   scoring.field_pairs(args.test_records, range(args.test_fields)), settings.target_fwhm)
    write_json(scores_path, {"tuned_on_validation_fields": settings.n_fields, "scores": scores})
    for name, row in scores.items():
        print(f"{name:>16}  {row['mean']:.2f} dB  " + " / ".join(f"{v:.2f}" for v in row["integrated"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
