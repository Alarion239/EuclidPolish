"""What the outskirt test runs on: the network on the LR grid and the re-observation of its output."""
from __future__ import annotations

from functools import cache

import numpy as np
import tensorflow as tf
from numpy.lib.stride_tricks import sliding_window_view

from euclid_polish.config import Config
from euclid_polish.eval import knee_attribution as ka
from euclid_polish.eval.battery.common import Battery, ModelInfo
from euclid_polish.eval.battery.reobservation import block_noise_factors, core_kernel
from euclid_polish.training.forward_onthefly import member_psf_sets

BANDS = [Config.get_band(n) for n in Config.HR_TARGET_BAND_NAMES]
SCALES = (1, 2, 4, 8)
TRIM = 10                       # LR px the VALID 41-px HR re-observation kernel trims
KERNEL_HALF = 10                # the fitted LR kernels are 21 × 21


@cache
def kernels() -> tf.Tensor:
    """The mean-ePSF 41 × 41 HR re-observation kernel per band ``(41, 41, 4, 1)``."""
    sets, _note = member_psf_sets(seed=0)
    k = np.stack([core_kernel(sets[b.name].mean().data) for b in BANDS], -1)
    return tf.constant(k[..., None], tf.float32)


def block_factors() -> np.ndarray:
    return np.array([block_noise_factors(b, SCALES) for b in BANDS])


def reobserve(img, kernel):
    """``(N, H, W, 4)`` HR electrons → ``(N, H/2 − 20, W/2 − 20, 4)`` archive grid (VALID)."""
    blurred = tf.nn.depthwise_conv2d(img, kernel, [1, 1, 1, 1], "VALID")
    return tf.nn.avg_pool2d(blurred, 2, 2, "VALID") * 4.0


def make_fns(net, kernel):
    knees = net.knees

    @tf.function(reduce_retracing=True)
    def forward(x):
        s = ka.asinh_stretch_multi_knee(x, knees)
        sr = net.predict_electrons(s)
        return sr, reobserve(sr, kernel)

    @tf.function(reduce_retracing=True)
    def gain(x, band):
        """∂ Σ A(SR)[..., band] / ∂ x (all input bands)."""
        with tf.GradientTape() as tape:
            tape.watch(x)
            s = ka.asinh_stretch_multi_knee(x, knees)
            a = reobserve(net.predict_electrons(s), kernel)
            total = tf.reduce_sum(tf.gather(a, band, axis=-1))
        return tape.gradient(total, x)

    return forward, gain


def rebin(x: np.ndarray) -> np.ndarray:
    """``(2h, 2w, C)`` summed over 2 × 2 blocks: an SR image on the LR grid."""
    h, w, c = x.shape
    return x.reshape(h // 2, 2, w // 2, 2, c).sum((1, 3))


def network(bt: Battery, info: ModelInfo):
    """``(forward, gain)`` of the model's served member."""
    net = ka.KneeNet.from_member(bt.runner.network(info).model)
    return make_fns(net, kernels())


def fit_kernel(R: np.ndarray, lrs: list[np.ndarray], factors: np.ndarray) -> np.ndarray:
    """Unit-sum 21 × 21 LR kernels ``K (4, 21, 21)`` with ``LR ≈ K ⊛ R``
    (inverse-variance least squares, the centre substituted out)."""
    H = KERNEL_HALF
    p = (2 * H + 1) ** 2
    c = p // 2
    XtX = np.zeros((4, p - 1, p - 1))
    Xty = np.zeros((4, p - 1))
    for r, lr in zip(R, lrs, strict=True):
        lr = np.asarray(lr, np.float64)
        r = np.asarray(r, np.float64)
        sky = ka.noise_sigma(lr) / factors[:, 0]
        for b in range(4):
            win = sliding_window_view(r[..., b], (2 * H + 1, 2 * H + 1)).reshape(-1, p)
            y = lr[H:-H, H:-H, b].ravel()
            ok = np.isfinite(y) & (y != 0)
            w = 1.0 / (sky[b] ** 2 + np.clip(y, 0, None))
            X = (np.delete(win, c, 1) - win[:, c:c + 1])[ok]
            t = (y - win[:, c])[ok]
            XtX[b] += X.T @ (X * w[ok][:, None])
            Xty[b] += X.T @ (t * w[ok])
    K = np.zeros((4, 2 * H + 1, 2 * H + 1))
    for b in range(4):
        k = np.linalg.solve(XtX[b], Xty[b])
        K[b] = np.insert(k, c, 1.0 - k.sum()).reshape(2 * H + 1, 2 * H + 1)
    return K
