"""Export a trained network to ONNX, for the viewer that runs it in the browser (``services/cutout/static``).

    PYTHONPATH=. python scripts/export_onnx.py CHECKPOINT_DIR services/cutout/static/NAME.onnx

The network must be EuclidPOLISH. The script needs ``tf2onnx``, ``onnx``
and ``onnxruntime``, which the project does not install: ``pip install --target DIR tf2onnx onnx
onnxruntime``, then put ``DIR`` in front of ``PYTHONPATH``.

The graph has one input ``lr``, a float32 array of shape ``(1, H, W, knees * 4)``: the electrons of the four
bands, stretched as ``asinh(e / q)`` at every knee ``q`` (channel ``k * 4 + b`` is band ``b`` at knee ``k``).
It returns ``(1, 2 H, 2 W, 4)`` electrons per output pixel.

* The weight norms of a loaded network initialize themselves inside a ``tf.cond``, which tf2onnx rejects. The
  network is therefore rebuilt with ``eager_weight_norm_init=True``; the script checks that its output is the
  same to the bit.
* tf2onnx leaves constants of the weight norms as unused inputs of the graph. They are removed.

The script compares the exported graph with TensorFlow on a synthetic field and fails if a pixel differs by
more than 1e-3 in relative terms.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import numpy as np
import onnx  # pyright: ignore[reportMissingImports]  (optional, see the docstring)
import onnxruntime as ort  # pyright: ignore[reportMissingImports]  (optional, see the docstring)
import tensorflow as tf
import tf2onnx  # pyright: ignore[reportMissingImports]  (optional, see the docstring)

from euclid_polish.training.inference import (
    infer_checkpoint_asinh_knees,
    infer_checkpoint_num_res_blocks,
    load_model_from_checkpoint,
)
from euclid_polish.training.models.output_knee import LearnedOutputKnee
from euclid_polish.training.models.wdsr import initialize_weight_norms, wdsr


def plain_graph_model(checkpoint_dir: str) -> tuple[tf.keras.Model, int]:
    """Load a network with no initialization left in its graph; return it and its input channels."""
    original = load_model_from_checkpoint(checkpoint_dir, scale=2)
    initialize_weight_norms(original)
    knee_layers = [layer for layer in original.layers if isinstance(layer, LearnedOutputKnee)]
    if len(knee_layers) != 1:
        raise SystemExit("export_onnx: only EuclidPOLISH networks are supported")
    head = knee_layers[0]
    n_in = int(original.input_shape[-1])
    n_out = int(original.output_shape[-1])
    blocks = infer_checkpoint_num_res_blocks(checkpoint_dir)
    if blocks is None:
        raise SystemExit(f"export_onnx: no readable network in {checkpoint_dir}")
    model = wdsr(scale=2, num_res_blocks=blocks, nchan_in=n_in, nchan_out=n_out,
                 input_knees=n_in // n_out, learned_output_knee=head.init_knee_e,
                 learned_knee_bounds=(head.min_e, head.max_e), eager_weight_norm_init=True)
    model.set_weights(original.get_weights())
    probe = np.random.default_rng(5).normal(0, 1, (1, 48, 48, n_in)).astype(np.float32)
    if not np.array_equal(model(probe).numpy(), original(probe).numpy()):
        raise SystemExit("export_onnx: rebuilt model differs from the checkpoint model")
    return model, n_in


def synthetic_input(knees: Sequence[float], size: int = 128) -> np.ndarray:
    """Return a noisy field of 4 bands with point sources of 10 to 1e4 electrons, stretched at ``knees``."""
    rng = np.random.default_rng(0)
    e = rng.normal(0, 3, (size, size, 4)).astype(np.float32)
    yy, xx = np.mgrid[:size, :size]
    for _ in range(20):
        cx, cy, a = rng.uniform(0, size), rng.uniform(0, size), 10 ** rng.uniform(1, 4)
        e += (a * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 8.0))[..., None]
    return np.concatenate([np.arcsinh(e / q) for q in knees], -1)[None].astype(np.float32)


def main() -> int:
    """Export, compare with TensorFlow, and return 0 if they agree."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("checkpoint_dir")
    parser.add_argument("output")
    args = parser.parse_args()

    knees = infer_checkpoint_asinh_knees(args.checkpoint_dir)
    model, n_in = plain_graph_model(args.checkpoint_dir)
    if not knees or len(knees) * 4 != n_in:
        raise SystemExit(f"export_onnx: knees {knees} do not match {n_in} input channels")
    spec = (tf.TensorSpec((1, None, None, n_in), tf.float32, name="lr"),)

    @tf.function(input_signature=spec)
    def forward(x):
        return model(x, training=False)

    proto, _ = tf2onnx.convert.from_function(forward, input_signature=spec, opset=17)
    for dead in [i for i in proto.graph.input if i.name != "lr"]:
        proto.graph.input.remove(dead)
    onnx.checker.check_model(proto)
    onnx.save(proto, args.output)

    x = synthetic_input(knees)
    ref = forward(tf.constant(x)).numpy()
    out = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"]).run(None, {"lr": x})[0]
    rel = float(np.max(np.abs(out - ref) / (np.abs(ref) + 1e-3)))
    print(f"wrote {args.output}: knees {list(knees)}, max relative difference vs TF {rel:.2e}")
    return 0 if rel < 1e-3 else 1


if __name__ == "__main__":
    sys.exit(main())
