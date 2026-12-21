"""Inference-side flux scaling of bright cores (euclid_polish_lab.eval.scale_blend)."""
import numpy as np

from euclid_polish_lab.eval.scale_blend import blend_weight, fill_blanks, scale_blend


def test_fill_blanks_takes_the_nearest_measured_pixel_per_band():
    lr = np.ones((8, 8, 4), np.float32)
    lr[..., 1] = 7.0
    lr[3, 3, :] = 0.0
    lr[4, 4, 2] = np.nan
    out = fill_blanks(lr)
    assert np.isfinite(out).all() and (out > 0).all()
    assert out[3, 3, 1] == 7.0 and out[3, 3, 0] == 1.0
    assert np.zeros((4, 4, 4), np.float32).sum() == fill_blanks(np.zeros((4, 4, 4), np.float32)).sum()


def test_weight_is_zero_on_faint_sky_and_one_on_bright_cores():
    lr = np.full((64, 64, 4), 10.0, np.float32)
    assert not blend_weight(lr).any()
    lr[24:40, 24:40, 0] = 1e6
    w = blend_weight(lr)
    assert w[32, 32] == 1.0 and w[0, 0] == 0.0


def test_blend_is_identity_off_the_cores_and_scales_a_nonlinear_net_on_them():
    def sr_fn(x):                       # a saturating "network": linear only when faint
        y = 1e4 * np.tanh(x / 1e4)
        return np.repeat(np.repeat(y, 2, axis=0), 2, axis=1) / 4.0
    lr = np.full((64, 64, 4), 10.0, np.float32)
    lr[28:36, 28:36, :] = 2e5
    lr[31, 31, :] = 0.0                 # blank pixel inside the core
    plain = sr_fn(lr)
    out, w = scale_blend(sr_fn, lr, 100.0)
    assert np.array_equal(out[:8, :8], plain[:8, :8])
    assert out[64, 64, 0] > 10 * plain[64, 64, 0]           # the saturated core comes back
    assert out[62, 62, 0] > 0.5 * 2e5 / 4                   # the blank pixel is filled
