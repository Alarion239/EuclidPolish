"""The figures of the report: MER panels and exposure-difference panels, cached on disk."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from euclid_polish.io.checksums import file_sha256

from . import BANDS
from .archive import read_json, save_json
from .text import number


def cached_figure(root, stem, records, render):
    """Resume report rendering only when input arrays and renderer are unchanged."""
    for row in records:
        if "arrays" in row and file_sha256(root / row["arrays"]) != row["arrays_sha256"]:
            raise ValueError("Measurement arrays changed since measurement")
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "records": records,
                "renderer_sha256": file_sha256(Path(__file__)),
                "matplotlib": matplotlib.__version__,
                "numpy": np.__version__,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    path = root / "figures" / (stem + ".png")
    record_path = path.with_suffix(".json")
    if path.exists() and record_path.exists():
        record = read_json(record_path)
        if record["fingerprint"] == fingerprint and record["png_sha256"] == file_sha256(path):
            return path
    path = render()
    save_json(record_path, {"fingerprint": fingerprint, "png_sha256": file_sha256(path)})
    return path


def panel(ax, array, title, mode="image"):
    a = np.asarray(array, float)
    values = a[np.isfinite(a)]
    if mode == "mask":
        im = ax.imshow(a, origin="lower", cmap="gray_r", vmin=0, vmax=1)
    elif mode == "z":
        im = ax.imshow(a, origin="lower", cmap="RdBu_r", vmin=-5, vmax=5)
    elif mode == "flags":
        im = ax.imshow(np.where(a > 0, np.log2(np.maximum(a, 1)) + 1, 0), origin="lower", cmap="magma")
    elif mode == "rms":
        logged = np.full(a.shape, np.nan)
        logged[a > 0] = np.log10(a[a > 0])
        finite = logged[np.isfinite(logged)]
        lo, hi = np.quantile(finite, [0.01, 0.99]) if finite.size else (0, 1)
        im = ax.imshow(logged, origin="lower", cmap="viridis", vmin=lo, vmax=hi)
    elif values.size:
        lo, hi = np.quantile(values, [0.01, 0.99])
        im = ax.imshow(a, origin="lower", cmap="gray" if mode == "image" else "viridis", vmin=lo, vmax=hi)
    else:
        im = ax.imshow(a, origin="lower", cmap="gray")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.figure.colorbar(im, ax=ax, fraction=0.045, pad=0.02)


def mer_figure(root, patch_id, rows):
    figure = Figure(figsize=(15, 11), layout="constrained")
    axes = figure.subplots(4, 5)
    for index, band in enumerate(BANDS):
        row = next((r for r in rows if r["band"] == band), None)
        if row is None or row["status"] != "measured":
            for ax in axes[index]:
                ax.axis("off")
            axes[index, 0].text(0.1, 0.5, f"{band}: unavailable", transform=axes[index, 0].transAxes)
            continue
        path = root / row["arrays"]
        if file_sha256(path) != row["arrays_sha256"]:
            raise ValueError("MER measurement arrays changed since measurement")
        with np.load(path) as a:
            panel(axes[index, 0], a["science"], f"{band}: science")
            panel(
                axes[index, 1],
                a["official_rms"],
                f"log10(total RMS); median {number(row['official_rms_median'])}",
                "rms",
            )
            panel(axes[index, 2], a["flags"], "Flags: log2(value)+1", "flags")
            panel(
                axes[index, 3],
                a["legacy_mask"],
                f"Legacy excluded: {row['legacy_mask_fraction']:.1%}",
                "mask",
            )
            panel(
                axes[index, 4],
                np.where(a["legacy_mask"], np.nan, a["legacy_residual"]),
                f"Used residual; MAD {number(row['legacy_mad'])}",
            )
    figure.suptitle(
        f"{patch_id} · reference-stack-equivalent electrons/pixel\n"
        "Image display clipped at 1st/99th percentiles; measurements retain the full distributions.",
        fontsize=12,
    )
    path = root / "figures" / (patch_id + "_mer.png")
    figure.savefig(path, dpi=105)
    return path


def difference_figure(root, row):
    figure = Figure(figsize=(12, 7), layout="constrained")
    axes = figure.subplots(2, 3)
    path = root / row["arrays"]
    if file_sha256(path) != row["arrays_sha256"]:
        raise ValueError("Difference arrays changed since measurement")
    with np.load(path) as a:
        panel(axes[0, 0], a["matched_a"], "Background-subtracted, matched A")
        panel(axes[0, 1], a["matched_b"], "Background-subtracted, matched B")
        panel(axes[0, 2], np.where(a["valid"], a["difference"], np.nan), "Difference A − B")
        panel(axes[1, 0], a["z"], "Z = difference / predicted RMS", "z")
        panel(axes[1, 1], a["valid"], "Valid transformation footprints", "mask")
        z = a["z"][np.isfinite(a["z"])]
        if z.size:
            counts, edges = np.histogram(z, bins=np.linspace(-8, 8, 81))
            axes[1, 2].stairs(counts / (z.size * np.diff(edges)), edges, color="#1a6c8e")
        x = np.linspace(-8, 8, 500)
        axes[1, 2].plot(x, np.exp(-x * x / 2) / np.sqrt(2 * np.pi), color="#b44b32", label="N(0,1)")
        axes[1, 2].set_yscale("log")
        axes[1, 2].set_xlabel("Z (display range ±8)")
        axes[1, 2].legend()
        axes[1, 2].set_title(
            f"All-tail statistics include pixels outside plot\nstd(Z)={number(row['statistics']['std_z'])}",
            fontsize=9,
        )
    figure.suptitle(
        f"{row['patch_id']} · {row['band']} · pair {row['pair_index']} · "
        f"{row['pixel_scale_arcsec']} arcsec/pixel"
    )
    path = root / "figures" / f"{row['patch_id']}_{row['band']}_pair{row['pair_index']}.png"
    figure.savefig(path, dpi=105)
    return path
