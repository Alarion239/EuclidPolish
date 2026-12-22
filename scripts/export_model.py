"""Export a trained model as a small portable folder.

    PYTHONPATH=. python scripts/export_model.py <checkpoint_dir> <out_dir>

``<checkpoint_dir>`` is a training checkpoint folder: a member folder, or its ``loss_best``, ``last``,
``final`` or ``milestones/step_*`` folder. ``<out_dir>`` gets ``polish.json`` (what the model expects and
returns, and the checksum of the weights) and ``weights.npz`` (the weights without training state). Load it
with ``euclid_polish.load_model("<out_dir>")``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from euclid_polish.inference import SuperResolver  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a trained model as a small portable folder.")
    parser.add_argument("checkpoint_dir", help="training checkpoint folder")
    parser.add_argument("out_dir", help="folder to write; created if needed")
    args = parser.parse_args(argv)
    try:
        model = SuperResolver.from_pretrained(args.checkpoint_dir)
        folder = model.save_pretrained(args.out_dir)
    except (OSError, ValueError) as error:
        print(f"export_model: {error}", file=sys.stderr)
        return 1
    size = sum(path.stat().st_size for path in folder.iterdir())
    print(f"{model!r}\nwrote {folder} ({size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
