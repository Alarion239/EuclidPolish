"""Self-test vector for the in-browser viewer (services/cutout/static/selftest.bin).

The viewer runs its first block through the model on the GPU (WebGPU) and
compares with this reference, computed here with ONNX Runtime on the CPU from
a 24x24 patch of real Euclid data (strips of sky, the poster galaxy's disk and
its core, so faint, medium and bright light are all in it). A GPU that computes the model wrongly
(e.g. reduced precision on some mobile GPUs) then falls back to the CPU.

    PYTHONPATH=.:<onnxlib> python scripts/viewer_selftest.py services/cutout/static/m291.onnx

Format (little-endian): float32 input (1, S, S, 32) asinh features, then float32
reference output (1, 2S, 2S, 4) electrons, S = 24.
"""
import os
import sys

import numpy as np
import onnxruntime as ort  # pyright: ignore[reportMissingImports] - installed by hand for this script

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from euclid_polish_lab.eval.battery.common import real_tile_input  # noqa: E402

S = 24
KNEES = [1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4]


def features(e):
    """(S, S, 4) electrons -> (1, S, S, 32) asinh(e/q), knee-major (k*4 + band).

    The same order as static/blocks_worker.js.
    """
    e = np.nan_to_num(e.astype(np.float64))
    x = np.concatenate([np.arcsinh(e / q) for q in KNEES], axis=-1)
    return x[None].astype(np.float32)


def main():
    model = sys.argv[1]
    out = os.path.join(os.path.dirname(model), "selftest.bin")
    _, lr = real_tile_input("poster/target_181255")
    c = lr.shape[0] // 2
    rows = slice(c - S // 2, c + S // 2)
    sky = lr[8:8 + S, 8:8 + S // 3]                     # the image corner: sky and noise
    disk = lr[rows, c - 4 * S:c - 4 * S + S // 3]       # disk west of the nucleus
    core = lr[rows, c - S // 6:c + S // 6]              # the core
    patch = np.concatenate([sky, disk, core], axis=1)
    x = features(patch)
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0].astype(np.float32)
    assert y.shape == (1, 2 * S, 2 * S, 4), y.shape
    with open(out, "wb") as f:
        f.write(x.astype("<f4").tobytes())
        f.write(y.astype("<f4").tobytes())
    print(f"wrote {out}: {os.path.getsize(out)} bytes; "
          f"LR VIS range {patch[..., 0].min():.1f}..{patch[..., 0].max():.1f} e-, "
          f"SR range {y.min():.3g}..{y.max():.3g}")


if __name__ == "__main__":
    main()
