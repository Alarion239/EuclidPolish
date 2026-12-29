"""Write a copy of a real-equivariance tile set (N, S, S, 4) float32 electrons
with the viewer's single-band NISP artefact mask applied to every tile, for
members trained with ``nisp_artefacts`` "real" or "mask" (their real-sky input is
masked too, that of "pasted" is not).

    mask_real_tiles.py IN.npy [OUT.npy]

OUT defaults to IN with ``_<input version>`` before the extension; a JSON
sidecar next to it records the source, the input version and the masked share.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from euclid_polish.sky.observation import nisp_artefacts as na  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out", nargs="?")
    a = ap.parse_args()
    src = Path(a.src)
    tag = na.INPUT_VERSION.split(":")[-1]
    out = Path(a.out) if a.out else src.with_name(f"{src.stem}_{tag}.npy")
    tiles = np.load(src, mmap_mode="r")
    dst = np.lib.format.open_memmap(out, mode="w+", dtype=np.float32, shape=tiles.shape)
    flagged = 0
    for i in range(tiles.shape[0]):
        dst[i], m = na.mask_field(np.asarray(tiles[i]))
        flagged += int(m.sum())
        if (i + 1) % 500 == 0:
            print(f"[{i + 1}/{tiles.shape[0]}]", flush=True)
    dst.flush()
    share = flagged / float(np.prod(tiles.shape[:3]) * 3)
    meta = {"source": str(src), "input_version": na.INPUT_VERSION, "n_tiles": int(tiles.shape[0]),
            "masked_nisp_share": share}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}: {tiles.shape[0]} tiles, {share:.5f} of NISP pixels masked")


if __name__ == "__main__":
    main()
